use {
    std::f64::consts::PI,
    burn::{
        prelude::*,
        tensor::activation::log_softmax,
    },
    dfs_cnot_env::{
        N_PAIRS,
        action::{Action, Gate},
        env::Env,
        observation::Observation,
    },
    rand::{
        Rng,
        distributions::{
            Distribution,
            WeightedIndex,
        },
    },
    crate::{
        model::ActorCritic,
        von_mises::VonMises,
    }
};

pub const MASKED_LOGIT: f32 = -1.0e9;

#[derive(Debug, Clone, Copy)]
pub struct Sampled{
    pub pair: usize,
    pub theta: f32,
    pub log_prob_d: f32,
    pub log_prob_c: f32,
    pub value: f32,
}

pub fn features(obs: &Observation) -> Vec<f32> {
    obs.flatten().into_iter().map(|x| x as f32).collect()
}

pub fn pulse(pair: usize, theta: f32) -> Action {
    Action::ApplyGate(Gate::new(pair, f64::from(theta)/PI))
}

pub fn act(
    model: &ActorCritic, 
    features: &[f32], 
    allowed_pairs: &[bool; N_PAIRS],
    device: &Device, 
    rng:&mut impl Rng,
) -> Sampled {

    let x = Tensor::<1>::from_floats(features, device).unsqueeze::<2>();
    let mask = Tensor::<1, Bool>::from_bool(allowed_pairs.as_slice(), device).unsqueeze::<2>();
    let out = model.forward(x);

    let logits = out.discrete_logits.mask_fill(mask.bool_not(), MASKED_LOGIT);
    let log_probs: Vec<f32> = log_softmax(logits, 1).into_data().try_into_vec().unwrap();
    let probs: Vec<f32> = log_probs.iter().map(|lp| lp.exp()).collect();
    let pair = WeightedIndex::new(&probs)
        .expect("discrete actor produced NaN, or the mask allows no pair")
        .sample(rng);

    let mu: Vec<f32> = out.cont_mu.into_data().try_into_vec().unwrap();
    let log_kappa: Vec<f32> = out.cont_log_kappa.into_data().try_into_vec().unwrap();
    let dist = VonMises::new(f64::from(mu[pair]), f64::from(log_kappa[pair]).exp())
        .expect("continuous actor produced a NaN or infinite parameter");
    let theta = dist.sample(rng) as f32;

    Sampled { 
        pair, 
        theta, 
        log_prob_d: log_probs[pair], 
        log_prob_c: dist.log_prob(theta.into()) as f32, 
        value: out.values.into_scalar::<f32>(), 
    }
}

pub fn act_greedy(
    model: &ActorCritic,
    features: &[f32],
    allowed_pairs: &[bool; N_PAIRS],
    device: &Device,
) -> (usize, f32) {
    let out = model.forward(Tensor::<1>::from_floats(features, device).unsqueeze::<2>());
    let logits: Vec<f32> = out.discrete_logits.into_data().try_into_vec().unwrap();
    let mu: Vec<f32> = out.cont_mu.into_data().try_into_vec().unwrap();
    let pair = (0..N_PAIRS)
        .filter(|&k| allowed_pairs[k])
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .expect("the mask allows no pair");

    (pair, mu[pair])
}

#[derive(Debug, Clone, PartialEq)]
pub struct Episode {
    pub circuit: Vec<Gate>,
    pub fidelity: f64,
}

#[derive(Debug, Default)]
pub struct Rollout {
    pub obs: Vec<Vec<f32>>,
    pub masks: Vec<[bool; N_PAIRS]>,
    pub pairs: Vec<usize>,
    pub thetas: Vec<f32>,
    pub log_probs_d: Vec<f32>,
    pub log_probs_c: Vec<f32>,
    pub values: Vec<f32>,
    pub rewards: Vec<f32>,
    pub dones: Vec<bool>,
    pub last_value: f32,
    pub episodes: Vec<Episode>,
}

pub fn collect_rollout(
    env: &mut Env,
    model: &ActorCritic,
    obs: &mut Observation,
    n_steps: usize,
    device: &Device,
    rng: &mut impl Rng,
) -> Rollout {

    let mut buf = Rollout::default();

    for _ in 0..n_steps {
        let x = features(obs);
        let s = act(model, &x, &obs.allowed_pairs, device, rng);
        let step = env.step(pulse(s.pair, s.theta));

        buf.obs.push(x);
        buf.masks.push(obs.allowed_pairs);
        buf.pairs.push(s.pair);
        buf.thetas.push(s.theta);
        buf.log_probs_d.push(s.log_prob_d);
        buf.log_probs_c.push(s.log_prob_c);
        buf.values.push(s.value);
        buf.rewards.push(step.reward as f32);
        buf.dones.push(step.done);

        if step.done {
            buf.episodes.push(Episode {circuit: env.state.circuit_sequence.clone(), fidelity: step.reward});
        }

        *obs = if step.done{env.reset()} else {step.observation};
    }
    buf.last_value = act(model, &features(obs), &obs.allowed_pairs, device, rng).value;
    
    buf
}

pub fn greedy_episode(env: &mut Env, model: &ActorCritic, device: &Device) -> Episode {
    let mut obs = env.reset();
    loop {
        let (pair, theta) = act_greedy(model, &features(&obs), &obs.allowed_pairs, device);
        let step = env.step(pulse(pair, theta));
        if step.done {
            return Episode { circuit: env.state.circuit_sequence.clone(), fidelity: step.reward };
        }
        obs = step.observation;
    }
}

#[cfg(test)]
mod tests {
    use dfs_cnot_env::{
        env::EnvConfig,
        fw_target::fw_cnot_gates,
        observation::observation_len,
    };
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    fn fong_wandzura() -> (Env, ActorCritic) {
        let env = Env::new(EnvConfig::fong_wandzura());
        let model = ActorCritic::new(observation_len(env.config.max_pulses), N_PAIRS, 32, &Device::default());
        (env, model)
    }

    #[test]
    fn fw_angles() {
        let mut env = Env::new(EnvConfig::fong_wandzura());
        env.reset();
        let results: Vec<_> = fw_cnot_gates()
            .into_iter()
            .map(|g| env.step(pulse(g.pair(), (PI * g.p()) as f32)))
            .collect();
        let last = results.last().unwrap();
        assert!(last.done);
        assert!(last.reward > 1.0 - 1e-6, "fidelity {}", last.reward);
    }

    #[test]
    fn act_respects_mask() {
        let (mut env, model) = fong_wandzura();
        let device = Device::default();
        let mut rng = StdRng::seed_from_u64(0);
        let x = features(&env.reset());
        let only_pair_2 = [false, false, true, false, false];
        for _ in 0..200 {
            let s = act(&model, &x, &only_pair_2, &device, &mut rng);
            assert_eq!(s.pair, 2);
            assert!(s.log_prob_d.abs() < 1e-6, "only one choice, so ln pi_d = 0: {}", s.log_prob_d);
            assert!((-std::f32::consts::PI..=std::f32::consts::PI).contains(&s.theta));
            assert!(s.log_prob_c.is_finite() && s.value.is_finite());
        }
    }

    #[test]
    fn rollout_records() {
        let (mut env, model) = fong_wandzura();
        let device = Device::default();
        let mut rng = StdRng::seed_from_u64(1);
        let mut obs = env.reset();

        let n = 50;
        let buf = collect_rollout(&mut env, &model, &mut obs, n, &device, &mut rng);

        for len in [
            buf.obs.len(), buf.masks.len(), buf.pairs.len(), buf.thetas.len(),
            buf.log_probs_d.len(), buf.log_probs_c.len(), buf.values.len(),
            buf.rewards.len(), buf.dones.len(),
        ] {
            assert_eq!(len, n);
        }
        assert_eq!(buf.obs[0].len(), observation_len(22));
        let done_at: Vec<usize> = (0..n).filter(|&t| buf.dones[t]).collect();
        assert_eq!(done_at, [21, 43]);
        for t in 0..n {
            assert!(buf.masks[t][buf.pairs[t]], "step {t} took a masked pair");
            if t > 0 && !buf.dones[t - 1] {
                assert!(!buf.masks[t][buf.pairs[t - 1]], "step {t} stored the wrong mask");
            }
            if buf.dones[t] {
                assert!((0.0..=1.0).contains(&buf.rewards[t]), "fidelity {}", buf.rewards[t]);
            } else {
                assert_eq!(buf.rewards[t], 0.0, "reward before the last pulse at step {t}");
            }
            assert!(buf.log_probs_d[t] <= 0.0 && buf.log_probs_c[t].is_finite());
        }
        assert_eq!(obs.n_pulses, 6);
        assert!(buf.last_value.is_finite());

        assert_eq!(buf.episodes.len(), 2);
        for (k, ep) in buf.episodes.iter().enumerate() {
            let steps = 22 * k..22 * (k + 1);
            let pairs: Vec<usize> = ep.circuit.iter().map(|g| g.pair()).collect();
            assert_eq!(pairs, buf.pairs[steps.clone()]);
            assert_eq!(ep.fidelity as f32, buf.rewards[steps.end - 1]);
        }
    }

    #[test]
    fn greedy_respects_mask() {
        let (mut env, model) = fong_wandzura();
        let x = features(&env.reset());
        let (pair, theta) = act_greedy(&model, &x, &[false, false, false, true, false], &Device::default());
        assert_eq!(pair, 3);
        assert!(theta.is_finite());
    }

    #[test]
    fn greedy_episode_deterministic() {
        let (mut env, model) = fong_wandzura();
        let device = Device::default();
        let first = greedy_episode(&mut env, &model, &device);
        assert_eq!(first.circuit.len(), 22);
        assert!((0.0..=1.0).contains(&first.fidelity), "fidelity {}", first.fidelity);
        assert_eq!(greedy_episode(&mut env, &model, &device), first);
    }
}
