use std::{
    fs,
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use burn::{grad_clipping::GradientClippingConfig, optim::AdamConfig, prelude::*};
use dfs_cnot_env::{
    N_PAIRS,
    env::{Env, EnvConfig},
    observation::observation_len,
};
use dfs_cnot_policy::{
    gae::compute_gae,
    loss::PpoConfig,
    model::ActorCritic,
    rollout::{Episode, Rollout, collect_rollout, greedy_episode},
    update::update,
};
use rand::{SeedableRng, rngs::StdRng};
use tensorboard_rs::summary_writer::SummaryWriter;

#[derive(Config, Debug)]
struct TrainConfig {
    ppo: PpoConfig,
    #[config(default = 1000)]
    iterations: usize,
    #[config(default = 256)]
    hidden: usize,
    #[config(default = 0.5)]
    max_grad_norm: f32,
    #[config(default = 10)]
    eval_every: usize,
    #[config(default = 0)]
    seed: u64,
}

fn main() {
    let cfg = match std::env::args().nth(1) {
        Some(path) => TrainConfig::load(&path).unwrap_or_else(|e| panic!("cannot read config {path}: {e}")),
        None => TrainConfig::new(PpoConfig::new()),
    };
    assert!(
        cfg.ppo.n_steps > 0 && cfg.ppo.minibatch_size > 0 && cfg.eval_every > 0,
        "n_steps, minibatch_size and eval_every must be positive"
    );
    let run_dir = new_run_dir(&cfg);
    cfg.save(run_dir.join("config.json")).expect("cannot write config.json");
    println!("run: {}", run_dir.display());

    let device = Device::default().autodiff();
    let inference = device.clone().without_autodiff();
    device.seed(cfg.seed);
    let mut rng = StdRng::seed_from_u64(cfg.seed);

    let mut env = Env::new(EnvConfig::fong_wandzura());
    let mut eval_env = Env::new(EnvConfig::fong_wandzura());
    let mut model = ActorCritic::new(observation_len(env.config.max_pulses), N_PAIRS, cfg.hidden, &device);
    let mut optim = AdamConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(cfg.max_grad_norm)))
        .init();
    let mut board = Board::new(&run_dir);
    let mut best: Option<Episode> = None;
    let mut obs = env.reset();
    let start = Instant::now();

    for iteration in 1..=cfg.iterations {
        let step = iteration * cfg.ppo.n_steps;

        let clock = Instant::now();
        let policy = model.valid();
        let buf = collect_rollout(&mut env, &policy, &mut obs, cfg.ppo.n_steps, &inference, &mut rng);
        let rollout_secs = clock.elapsed().as_secs_f64();
        let angle = AngleStats::of(&policy, &buf, &inference);

        let clock = Instant::now();
        let (advantages, returns) = compute_gae(&buf, cfg.ppo.gamma, cfg.ppo.gae_lambda);
        let (next, stats) = update(model, &mut optim, &buf, &advantages, &returns, &cfg.ppo, &device, &mut rng);
        model = next;
        let update_secs = clock.elapsed().as_secs_f64();

        let greedy = (iteration % cfg.eval_every == 0 || iteration == cfg.iterations)
            .then(|| greedy_episode(&mut eval_env, &model.valid(), &inference));

        for ep in buf.episodes.iter().chain(&greedy) {
            if best.as_ref().is_none_or(|b| ep.fidelity > b.fidelity) {
                save_circuit(&run_dir.join("best_circuit.csv"), ep, step);
                best = Some(ep.clone());
            }
        }

        let fidelities: Vec<f64> = buf.episodes.iter().map(|ep| ep.fidelity).collect();
        let mean_fidelity = fidelities.iter().sum::<f64>() / fidelities.len() as f64;
        if !fidelities.is_empty() {
            board.scalar("fidelity/mean", mean_fidelity, step);
            board.scalar("fidelity/max", fidelities.iter().copied().fold(f64::MIN, f64::max), step);
        }
        let best_fidelity = best.as_ref().map_or(f64::NAN, |b| b.fidelity);
        if best.is_some() {
            board.scalar("fidelity/best", best_fidelity, step);
            board.scalar("fidelity/best_nines", nines(best_fidelity), step);
        }
        if let Some(g) = &greedy {
            board.scalar("eval/greedy_fidelity", g.fidelity, step);
        }
        board.scalar("loss/policy", stats.policy_loss, step);
        board.scalar("loss/value", stats.value_loss, step);
        board.scalar("loss/entropy_pair", stats.entropy_d, step);
        board.scalar("loss/entropy_angle", stats.entropy_c, step);
        board.scalar("ppo/approx_kl_pair", stats.approx_kl_d, step);
        board.scalar("ppo/approx_kl_angle", stats.approx_kl_c, step);
        board.scalar("ppo/clip_frac_pair", stats.clip_frac_d, step);
        board.scalar("ppo/clip_frac_angle", stats.clip_frac_c, step);
        for (pair, log_kappa) in angle.mean_log_kappa.iter().enumerate() {
            board.scalar(&format!("angle/log_kappa_pair{pair}"), *log_kappa, step);
        }
        board.scalar("angle/max_abs_mu", angle.max_abs_mu, step);
        board.scalar("speed/env_steps_per_sec", cfg.ppo.n_steps as f64 / rollout_secs, step);
        board.scalar("speed/update_secs", update_secs, step);
        board.flush();

        println!(
            "iter {iteration:>5} | {step:>9} steps | F mean {mean_fidelity:.4} best {best_fidelity:.6}{} \
             | kl {:.4}/{:.4} clip {:.2}/{:.2} | {:.0} steps/s | {:.0} s",
            greedy.as_ref().map_or(String::new(), |g| format!(" greedy {:.4}", g.fidelity)),
            stats.approx_kl_d,
            stats.approx_kl_c,
            stats.clip_frac_d,
            stats.clip_frac_c,
            cfg.ppo.n_steps as f64 / rollout_secs,
            start.elapsed().as_secs_f64(),
        );
    }

    if let Some(b) = &best {
        println!("best fidelity {} ({:.2} nines), saved in {}", b.fidelity, nines(b.fidelity), run_dir.join("best_circuit.csv").display());
    }
}

struct Board(SummaryWriter);

impl Board {
    fn new(dir: &Path) -> Self {
        Self(SummaryWriter::new(dir))
    }

    fn scalar(&mut self, tag: &str, value: impl Into<f64>, step: usize) {
        self.0.add_scalar(tag, value.into() as f32, step);
    }

    fn flush(&mut self) {
        self.0.flush();
    }
}

struct AngleStats {
    mean_log_kappa: Vec<f32>,
    max_abs_mu: f32,
}

impl AngleStats {
    fn of(model: &ActorCritic, buf: &Rollout, device: &Device) -> Self {
        let shape = [buf.obs.len(), buf.obs[0].len()];
        let out = model.forward(Tensor::from_data(TensorData::new(buf.obs.concat(), shape), device));
        Self {
            mean_log_kappa: out.cont_log_kappa.mean_dim(0).into_data().try_into_vec().unwrap(),
            max_abs_mu: out.cont_mu.abs().max().into_scalar(),
        }
    }
}

fn nines(fidelity: f64) -> f64 {
    -(1.0 - fidelity).max(1e-15).log10()
}

fn new_run_dir(cfg: &TrainConfig) -> PathBuf {
    let started = SystemTime::now().duration_since(UNIX_EPOCH).expect("clock is before 1970").as_secs();
    let mode = if cfg.ppo.separate_ratios { "hppo" } else { "joint" };
    let dir = Path::new("runs").join(format!("{started}_{mode}_seed{}", cfg.seed));
    fs::create_dir_all("runs").expect("cannot create runs/");
    fs::create_dir(&dir).unwrap_or_else(|e| panic!("cannot create {}: {e}", dir.display()));
    dir
}

fn save_circuit(path: &Path, ep: &Episode, step: usize) {
    let mut csv = format!("# fidelity {}, found after {step} env steps\npulse,pair,power\n", ep.fidelity);
    for (pulse, gate) in ep.circuit.iter().enumerate() {
        csv.push_str(&format!("{pulse},{},{}\n", gate.pair(), gate.p()));
    }
    let tmp = path.with_extension("csv.tmp");
    fs::write(&tmp, csv)
        .and_then(|()| fs::rename(&tmp, path))
        .unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
}
