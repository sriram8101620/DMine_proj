use {
    crate::{
        model::ActorCritic,
        rollout::{MASKED_LOGIT, Rollout},
        von_mises,
    }, 
    burn::{
        prelude::*, tensor::activation::log_softmax,
    }, 
    dfs_cnot_env::N_PAIRS,
};

#[derive(Config, Debug)]
pub struct PpoConfig {
    #[config(default = 2200)]   pub n_steps: usize,
    #[config(default = 10)]     pub n_epochs: usize,
    #[config(default = 64)]     pub minibatch_size: usize,
    #[config(default = 1.0)]    pub gamma: f32,
    #[config(default = 0.95)]   pub gae_lambda: f32,
    #[config(default = 0.2)]    pub clip_eps: f32,
    #[config(default = 0.5)]    pub value_coeff: f32,
    #[config(default = 0.01)]   pub entropy_coeff: f32,
    #[config(default = 0.0)]    pub entropy_coeff_c: f32,
    #[config(default = true)]   pub separate_ratios: bool,
    #[config(default = 3e-4)]   pub learning_rate: f64,
}

#[derive(Debug, Clone)]
pub struct Batch {
    pub obs: Tensor<2>,
    pub masks: Tensor<2, Bool>,
    pub pairs: Tensor<1, Int>,
    pub thetas: Tensor<1>,
    pub old_log_probs_d: Tensor<1>,
    pub old_log_probs_c: Tensor<1>,
    pub advantages: Tensor<1>,
    pub returns: Tensor<1>,
}

impl Batch {
    pub fn new(buf: &Rollout, idx: &[usize], advantages: &[f32], returns: &[f32], device: &Device) -> Self {
        let rows = |v: &[f32]| {
            let picked: Vec<f32> = idx.iter().map(|&i| v[i]).collect();
            Tensor::<1>::from_floats(picked.as_slice(), device)
        };

        let obs_dim = buf.obs[0].len();
        let obs: Vec<f32> = idx.iter().flat_map(|&i| buf.obs[i].iter().copied()).collect();
        let masks: Vec<bool> = idx.iter().flat_map(|&i| buf.masks[i]).collect();
        let pairs: Vec<i64> = idx.iter().map(|&i| buf.pairs[i] as i64).collect();

        Self {
            obs: Tensor::from_data(TensorData::new(obs, [idx.len(), obs_dim]), device),
            masks: Tensor::from_data(TensorData::new(masks, [idx.len(), N_PAIRS]), device),
            pairs: Tensor::from_ints(pairs.as_slice(), device),
            thetas: rows(&buf.thetas),
            old_log_probs_d: rows(&buf.log_probs_d),
            old_log_probs_c: rows(&buf.log_probs_c),
            advantages: rows(advantages),
            returns: rows(returns),
        }
    }
}

#[derive(Debug)]
pub struct Evaluation {
    pub log_probs_d: Tensor<1>,
    pub log_probs_c: Tensor<1>,
    pub entropy_d: Tensor<1>,
    pub entropy_c: Tensor<1>,
    pub values: Tensor<1>,
}

pub fn evaluate(model: &ActorCritic, batch: &Batch) -> Evaluation {
    let out = model.forward(batch.obs.clone());
    let chosen: Tensor<2, Int> = batch.pairs.clone().unsqueeze_dim(1);

    let logits = out.discrete_logits.mask_fill(batch.masks.clone().bool_not(), MASKED_LOGIT);
    let log_probs = log_softmax(logits, 1);
    let log_probs_d = log_probs.clone().gather(1, chosen.clone()).squeeze_dim(1);
    let entropy_d = -(log_probs.clone().exp() * log_probs).sum_dim(1).squeeze_dim(1);

    let mu = out.cont_mu.gather(1, chosen.clone()).squeeze_dim(1);
    let kappa = out.cont_log_kappa.gather(1, chosen).squeeze_dim(1).exp();
    let entropy_c = von_mises::entropy_tensor(kappa.clone());
    let log_probs_c = von_mises::log_prob_tensor(batch.thetas.clone(), mu, kappa);

    Evaluation { log_probs_d, log_probs_c, entropy_d, entropy_c, values: out.values }
}

#[derive(Debug)]
pub struct Loss {
    pub total: Tensor<1>,
    pub policy: Tensor<1>,
    pub value: Tensor<1>,
    pub entropy_d: Tensor<1>,
    pub entropy_c: Tensor<1>,
    pub approx_kl_d: Tensor<1>,
    pub approx_kl_c: Tensor<1>,
    pub clip_frac_d: Tensor<1>,
    pub clip_frac_c: Tensor<1>,
}

pub fn ppo_loss(
    model: &ActorCritic,
    batch: Batch,
    cfg: &PpoConfig
) -> Loss {
    let e = evaluate(model, &batch);
    let adv = batch.advantages;

    let log_ratio_d = e.log_probs_d - batch.old_log_probs_d;
    let log_ratio_c = e.log_probs_c - batch.old_log_probs_c;

    let policy = if cfg.separate_ratios{
        let ratio_d = ratio(log_ratio_d.clone());
        let ratio_c = ratio(log_ratio_c.clone());
        clipped_surrogate(ratio_d, adv.clone(), cfg.clip_eps) + clipped_surrogate(ratio_c, adv, cfg.clip_eps)
    }
    else {
        let joint = ratio(log_ratio_d.clone() + log_ratio_c.clone());
        clipped_surrogate(joint, adv, cfg.clip_eps)
    };

    let value = (e.values - batch.returns).powf_scalar(2.0).mean();
    let entropy_d = e.entropy_d.mean();
    let entropy_c = e.entropy_c.mean();
    let total = policy.clone() + value.clone().mul_scalar(cfg.value_coeff) - entropy_d.clone().mul_scalar(cfg.entropy_coeff) - entropy_c.clone().mul_scalar(cfg.entropy_coeff_c);

    Loss { 
        total, 
        policy, 
        value, 
        entropy_d,
        entropy_c,
        approx_kl_d: approx_kl(log_ratio_d.clone()),
        approx_kl_c: approx_kl(log_ratio_c.clone()),
        clip_frac_d: clip_fraction(log_ratio_d, cfg.clip_eps),
        clip_frac_c: clip_fraction(log_ratio_c, cfg.clip_eps),
    }
}

fn ratio(log_ratio: Tensor<1>) -> Tensor<1> {
    log_ratio.clamp(-20.0, 20.0).exp()
}

fn clipped_surrogate(ratio: Tensor<1>, advantages: Tensor<1>, eps: f32) -> Tensor<1> {
    let unclipped = ratio.clone() * advantages.clone();
    let clipped = ratio.clamp(1.0 - eps, 1.0 + eps) * advantages;
    -unclipped.min_pair(clipped).mean()
}

fn approx_kl(log_ratio: Tensor<1>) -> Tensor<1> {
    let log_ratio = log_ratio.detach().clamp(-20.0, 20.0);
    (log_ratio.clone().exp().sub_scalar(1.0) - log_ratio).mean()
}

fn clip_fraction(log_ratio: Tensor<1>, eps: f32) -> Tensor<1> {
    ratio(log_ratio.detach()).sub_scalar(1.0).abs().greater_elem(eps).float().mean()
}

#[cfg(test)]
mod tests {
    use dfs_cnot_env::{
        env::{Env, EnvConfig},
        observation::observation_len,
    };
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::rollout::collect_rollout;

    fn setup(device: &Device, advantages: &[f32]) -> (ActorCritic, Rollout, Batch) {
        let mut env = Env::new(EnvConfig::fong_wandzura());
        let model = ActorCritic::new(observation_len(22), N_PAIRS, 32, device);
        let mut rng = StdRng::seed_from_u64(7);
        let mut obs = env.reset();
        let buf = collect_rollout(&mut env, &model, &mut obs, 44, device, &mut rng);
        let idx: Vec<usize> = (0..44).collect();
        let batch = Batch::new(&buf, &idx, advantages, &buf.values, device);
        (model, buf, batch)
    }

    fn to_vec(t: Tensor<1>) -> Vec<f32> {
        t.into_data().try_into_vec().unwrap()
    }

    fn scalar(t: Tensor<1>) -> f32 {
        t.into_scalar::<f32>()
    }

    #[test]
    fn log_probs_match_rollout() {
        let device = Device::default();
        let (model, buf, batch) = setup(&device, &[0.0; 44]);
        let e = evaluate(&model, &batch);
        for (name, got, want) in [
            ("ln pi_d", to_vec(e.log_probs_d), &buf.log_probs_d),
            ("ln pi_c", to_vec(e.log_probs_c), &buf.log_probs_c),
            ("V", to_vec(e.values), &buf.values),
        ] {
            for (t, (g, w)) in got.iter().zip(want).enumerate() {
                assert!((g - w).abs() < 1e-4, "{name} at step {t}: loss {g} vs act {w}");
            }
        }
    }

    #[test]
    fn masked_entropy() {
        let device = Device::default();
        let (model, buf, batch) = setup(&device, &[0.0; 44]);
        let entropy = to_vec(evaluate(&model, &batch).entropy_d);
        for (t, h) in entropy.iter().enumerate() {
            let allowed = buf.masks[t].iter().filter(|&&a| a).count() as f32;
            assert!(h.is_finite() && *h >= 0.0 && *h <= allowed.ln() + 1e-5, "step {t}: H = {h}");
        }
    }

    #[test]
    fn policy_loss_at_unit_ratio() {
        let device = Device::default();
        let advantages: Vec<f32> = (0..44).map(|i| (i as f32 * 0.37).sin()).collect();
        let mean = advantages.iter().sum::<f32>() / 44.0;
        let (model, _, batch) = setup(&device, &advantages);
        for (separate, actors) in [(true, 2.0), (false, 1.0)] {
            let cfg = PpoConfig::new().with_separate_ratios(separate);
            let policy = scalar(ppo_loss(&model, batch.clone(), &cfg).policy);
            assert!((policy + actors * mean).abs() < 1e-4, "separate = {separate}: {policy}");
        }
    }

    fn policy_grad_wrt_obs(model: &ActorCritic, mut batch: Batch, separate: bool) -> Vec<f32> {
        let cfg = PpoConfig::new()
            .with_value_coeff(0.0)
            .with_entropy_coeff(0.0)
            .with_entropy_coeff_c(0.0)
            .with_separate_ratios(separate);
        batch.obs = batch.obs.require_grad();
        let obs = batch.obs.clone();
        let grads = ppo_loss(model, batch, &cfg).total.backward();
        obs.grad(&grads).unwrap().flatten::<1>(0, 1).into_data().try_into_vec().unwrap()
    }

    #[test]
    fn clip_zeroes_gradient() {
        let device = Device::default().autodiff();
        let (model, _, batch) = setup(&device, &[1.0; 44]);
        for separate in [true, false] {
            let inside = policy_grad_wrt_obs(&model, batch.clone(), separate);
            assert!(inside.iter().any(|&g| g != 0.0), "separate = {separate}");

            let mut moved = batch.clone();
            moved.old_log_probs_d = moved.old_log_probs_d.sub_scalar(2.0_f32.ln());
            moved.old_log_probs_c = moved.old_log_probs_c.sub_scalar(2.0_f32.ln());
            let outside = policy_grad_wrt_obs(&model, moved, separate);
            assert!(outside.iter().all(|&g| g == 0.0), "separate = {separate}");
        }
    }

    #[test]
    fn extreme_log_ratios() {
        let device = Device::default().autodiff();
        let advantages: Vec<f32> = (0..44).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let (model, _, batch) = setup(&device, &advantages);
        for shift in [1000.0_f32, -1000.0] {
            for separate in [true, false] {
                let mut far = batch.clone();
                far.old_log_probs_d = far.old_log_probs_d.add_scalar(shift);
                far.old_log_probs_c = far.old_log_probs_c.add_scalar(shift);
                let loss = ppo_loss(&model, far.clone(), &PpoConfig::new().with_separate_ratios(separate));
                assert!(scalar(loss.total.clone()).is_finite(), "shift {shift}, separate = {separate}");
                let grad = policy_grad_wrt_obs(&model, far, separate);
                assert!(grad.iter().all(|g| g.is_finite()), "shift {shift}, separate = {separate}");
            }
        }
    }

    #[test]
    fn kl_and_clip_diagnostics() {
        let device = Device::default();
        let (model, _, batch) = setup(&device, &[0.0; 44]);
        let cfg = PpoConfig::new();

        let unchanged = ppo_loss(&model, batch.clone(), &cfg);
        for (name, v) in [
            ("kl_d", unchanged.approx_kl_d), ("kl_c", unchanged.approx_kl_c),
            ("clip_d", unchanged.clip_frac_d), ("clip_c", unchanged.clip_frac_c),
        ] {
            assert!(scalar(v).abs() < 1e-5, "{name} should be 0 before any update");
        }

        let mut moved = batch;
        moved.old_log_probs_d = moved.old_log_probs_d.sub_scalar(2.0_f32.ln());
        moved.old_log_probs_c = moved.old_log_probs_c.sub_scalar(2.0_f32.ln());
        let loss = ppo_loss(&model, moved, &cfg);
        let want_kl = 1.0 - 2.0_f32.ln();
        assert!((scalar(loss.approx_kl_d) - want_kl).abs() < 1e-4);
        assert!((scalar(loss.approx_kl_c) - want_kl).abs() < 1e-4);
        assert_eq!(scalar(loss.clip_frac_d), 1.0);
        assert_eq!(scalar(loss.clip_frac_c), 1.0);
    }

    #[test]
    fn angle_entropy() {
        let device = Device::default();
        let (model, buf, batch) = setup(&device, &[0.0; 44]);
        let log_kappa: Vec<f32> =
            model.forward(batch.obs.clone()).cont_log_kappa.into_data().try_into_vec().unwrap();
        let got = to_vec(evaluate(&model, &batch).entropy_c);
        for (t, h) in got.iter().enumerate() {
            let kappa = f64::from(log_kappa[t * N_PAIRS + buf.pairs[t]].exp());
            let want = von_mises::VonMises::new(0.0, kappa).unwrap().entropy();
            assert!((f64::from(*h) - want).abs() < 1e-5, "step {t}: {h} vs {want}");
        }
    }

    #[test]
    fn angle_entropy_coeff() {
        let device = Device::default();
        let (model, _, batch) = setup(&device, &[0.0; 44]);
        let base = PpoConfig::new().with_value_coeff(0.0).with_entropy_coeff(0.0);
        assert_eq!(base.entropy_coeff_c, 0.0);
        let off = ppo_loss(&model, batch.clone(), &base);
        let on = ppo_loss(&model, batch, &base.clone().with_entropy_coeff_c(0.5));
        let h = scalar(on.entropy_c);
        assert!(scalar(off.total).abs() < 1e-6);
        assert!((scalar(on.total) + 0.5 * h).abs() < 1e-5, "total vs -0.5*{h}");
    }
}