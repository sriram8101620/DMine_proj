use{
    crate::{
        loss::{Batch, PpoConfig, ppo_loss}, 
        model::ActorCritic, 
        rollout::Rollout,
    }, 
    burn::{
        optim::{
            GradientsParams,
            ModuleOptimizer,
        }, 
        prelude::*,
    }, 
    rand::{
        Rng,
        seq::SliceRandom,
    },
};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UpdateStats {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy_d: f32,
    pub entropy_c: f32,
    pub approx_kl_d: f32,
    pub approx_kl_c: f32,
    pub clip_frac_d: f32,
    pub clip_frac_c: f32,
}
#[allow(clippy::too_many_arguments)]
pub fn update(
    mut model: ActorCritic,
    optim: &mut ModuleOptimizer,
    buf: &Rollout,
    advantages: &[f32],
    returns: &[f32],
    cfg: &PpoConfig,
    device: &Device,
    rng: &mut impl Rng,
) -> (ActorCritic, UpdateStats) {

    assert_eq!(advantages.len(), buf.pairs.len(), "one advantage per rollout");
    assert_eq!(returns.len(), buf.pairs.len(), "one return per rollout step");

    let advantages = normalize(advantages);
    let mut indices: Vec<usize> = (0..buf.pairs.len()).collect();
    let mut sum = UpdateStats::default();
    let mut n_minibatches = 0;

    for _epoch in 0..cfg.n_epochs {
        indices.shuffle(rng);
        for chunk in indices.chunks(cfg.minibatch_size) {
            let batch = Batch::new(buf, chunk, &advantages, returns, device);
            let loss = ppo_loss(&model, batch, cfg);

            sum.policy_loss += loss.policy.into_scalar::<f32>();
            sum.value_loss += loss.value.into_scalar::<f32>();
            sum.entropy_d += loss.entropy_d.into_scalar::<f32>();
            sum.entropy_c += loss.entropy_c.into_scalar::<f32>();

            sum.approx_kl_d += loss.approx_kl_d.into_scalar::<f32>();
            sum.approx_kl_c += loss.approx_kl_c.into_scalar::<f32>();
            sum.clip_frac_d += loss.clip_frac_d.into_scalar::<f32>();
            sum.clip_frac_c += loss.clip_frac_c.into_scalar::<f32>();

            n_minibatches += 1;

            let grads = GradientsParams::from_grads(loss.total.backward(), &model);
            model = optim.step(cfg.learning_rate, model, grads);
        }
    }

    let n = n_minibatches.max(1) as f32;
    let stats = UpdateStats {
        policy_loss: sum.policy_loss/n,
        value_loss:sum.value_loss/n,
        entropy_d: sum.entropy_d/n,
        entropy_c: sum.entropy_c/n,
        approx_kl_d: sum.approx_kl_d/n,
        approx_kl_c: sum.approx_kl_c/n,
        clip_frac_d: sum.clip_frac_d/n,
        clip_frac_c: sum.clip_frac_c/n,
    };

    (model, stats)
}

fn normalize(x: &[f32]) -> Vec<f32> {
    let n =x.len() as f32;
    let mean = x.iter().sum::<f32>()/n;
    let std = (x.iter().map(|a| (a-mean).powi(2)).sum::<f32>()/n).sqrt();
    x.iter().map(|a| (a-mean)/(std + 1e-8)).collect()
}

#[cfg(test)]
mod tests {
    use burn::{grad_clipping::GradientClippingConfig, optim::AdamConfig};
    use dfs_cnot_env::{
        N_PAIRS,
        env::{Env, EnvConfig},
        observation::observation_len,
    };
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::{
        gae::compute_gae,
        loss::evaluate,
        rollout::collect_rollout,
    };

    fn optimizer() -> ModuleOptimizer {
        AdamConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(0.5)))
            .init()
    }

    #[test]
    fn normalize_advantages() {
        let z = normalize(&[1.0, 2.0, 3.0, 10.0]);
        let mean = z.iter().sum::<f32>() / 4.0;
        let var = z.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6 && (var - 1.0).abs() < 1e-5, "{z:?}");
        assert_eq!(normalize(&[0.7; 5]), [0.0; 5]);
    }

    #[test]
    fn update_follows_advantage() {
        let device = Device::default().autodiff();
        let mut env = Env::new(EnvConfig::fong_wandzura());
        let model = ActorCritic::new(observation_len(22), N_PAIRS, 32, &device);
        let mut rng = StdRng::seed_from_u64(3);
        let mut obs = env.reset();
        let buf = collect_rollout(&mut env, &model, &mut obs, 88, &device, &mut rng);

        let signs: Vec<f32> = (0..88).map(|t| if t % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let cfg = PpoConfig::new().with_n_epochs(4).with_minibatch_size(22).with_learning_rate(1e-3);
        let (model, stats) = update(model, &mut optimizer(), &buf, &signs, &buf.values, &cfg, &device, &mut rng);
        assert!(stats.policy_loss.is_finite() && stats.value_loss.is_finite() && stats.entropy_d.is_finite());

        let all: Vec<usize> = (0..88).collect();
        let e = evaluate(&model, &Batch::new(&buf, &all, &signs, &buf.values, &device));
        for (name, new, old) in [
            ("pair", e.log_probs_d, &buf.log_probs_d),
            ("angle", e.log_probs_c, &buf.log_probs_c),
        ] {
            let new: Vec<f32> = new.into_data().try_into_vec().unwrap();
            let gain = |sign: f32| {
                let moved: Vec<f32> = (0..88).filter(|&t| signs[t] == sign).map(|t| new[t] - old[t]).collect();
                moved.iter().sum::<f32>() / moved.len() as f32
            };
            assert!(gain(1.0) > gain(-1.0), "{name}: +1 actions moved {}, -1 actions {}", gain(1.0), gain(-1.0));
        }
    }

    #[test]
    fn ppo_iteration() {
        let device = Device::default().autodiff();
        let cfg = PpoConfig::new().with_n_steps(66).with_n_epochs(2).with_minibatch_size(32);
        let mut env = Env::new(EnvConfig::fong_wandzura());
        let mut model = ActorCritic::new(observation_len(22), N_PAIRS, 32, &device);
        let mut optim = optimizer();
        let mut rng = StdRng::seed_from_u64(4);
        let mut obs = env.reset();
        for _ in 0..2 {
            let buf = collect_rollout(&mut env, &model, &mut obs, cfg.n_steps, &device, &mut rng);
            let (advantages, returns) = compute_gae(&buf, cfg.gamma, cfg.gae_lambda);
            let (next, stats) = update(model, &mut optim, &buf, &advantages, &returns, &cfg, &device, &mut rng);
            model = next;
            assert!(stats.policy_loss.is_finite() && stats.value_loss.is_finite(), "{stats:?}");
            assert!(stats.entropy_d > 0.0 && stats.entropy_d <= 5.0_f32.ln(), "{stats:?}");
            assert!(stats.entropy_c.is_finite() && stats.entropy_c <= (2.0 * std::f32::consts::PI).ln(), "{stats:?}");
            for kl in [stats.approx_kl_d, stats.approx_kl_c] {
                assert!(kl.is_finite() && kl >= 0.0, "{stats:?}");
            }
            for clip in [stats.clip_frac_d, stats.clip_frac_c] {
                assert!((0.0..=1.0).contains(&clip), "{stats:?}");
            }
        }
    }

    #[test]
    fn angle_entropy_bonus() {
        let device = Device::default().autodiff();
        let mut env = Env::new(EnvConfig::fong_wandzura());
        let model = ActorCritic::new(observation_len(22), N_PAIRS, 32, &device);
        let mut rng = StdRng::seed_from_u64(5);
        let mut obs = env.reset();
        let buf = collect_rollout(&mut env, &model, &mut obs, 88, &device, &mut rng);

        let all: Vec<usize> = (0..88).collect();
        let zeros = [0.0; 88];
        let mean_entropy = |m: &ActorCritic| {
            let h: Vec<f32> = evaluate(m, &Batch::new(&buf, &all, &zeros, &buf.values, &device))
                .entropy_c.into_data().try_into_vec().unwrap();
            h.iter().sum::<f32>() / h.len() as f32
        };
        let before = mean_entropy(&model);
        let cfg = PpoConfig::new()
            .with_n_epochs(4).with_minibatch_size(22).with_learning_rate(1e-3)
            .with_value_coeff(0.0).with_entropy_coeff(0.0).with_entropy_coeff_c(1.0);
        let (model, stats) = update(model, &mut optimizer(), &buf, &zeros, &buf.values, &cfg, &device, &mut rng);
        let after = mean_entropy(&model);
        assert!(stats.entropy_c.is_finite());
        assert!(after > before + 1e-3, "angle entropy {before} -> {after}");
    }
}
