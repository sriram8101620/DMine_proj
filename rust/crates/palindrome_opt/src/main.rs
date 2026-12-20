mod insert;
mod optimizer;

use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use dfs_cnot_env::action::{Action, Gate};
use dfs_cnot_env::env::{Env, EnvConfig};
use dfs_cnot_env::fw_target::fw_cnot_gates;
use dfs_cnot_env::N_PAIRS;
use optimizer::{multistart, polish, polish_lr, seq_rng, Model, Multi, HIT_THR};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const NAMES: [&str; N_PAIRS] = ["A3A2", "A2A1", "A1B1", "B1B2", "B2B3"];

fn read_sequences(path: &str) -> Vec<Vec<usize>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap_or("").trim().split(',').collect();
    let c = header.iter().position(|&h| h == "pairs").unwrap_or_else(|| panic!("{path}: no column `pairs`"));
    lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let field = l.split(',').nth(c).unwrap_or_else(|| panic!("{path}: short line {l}"));
            let s: Vec<usize> = field.split_whitespace()
                .map(|w| NAMES.iter().position(|&n| n == w).unwrap_or_else(|| panic!("unknown pair {w}")))
                .collect();
            assert!(s.windows(2).all(|w| w[0] != w[1]), "repeated neighbouring pair in {l}");
            s
        })
        .collect()
}

fn letters(s: &[usize]) -> String { s.iter().map(|&k| NAMES[k]).collect::<Vec<_>>().join(" ") }

fn commute(a: usize, b: usize) -> bool { a.abs_diff(b) >= 2 }

fn equivalent(u: &[usize], v: &[usize]) -> bool {
    if u.len() != v.len() { return false; }
    for a in 0..N_PAIRS {
        for b in a..N_PAIRS {
            if a != b && commute(a, b) { continue; }
            let pu = u.iter().filter(|&&x| x == a || x == b);
            let pv = v.iter().filter(|&&x| x == a || x == b);
            if !pu.eq(pv) { return false; }
        }
    }
    true
}

fn carry_powers(u: &[usize], pu: &[f64], v: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; v.len()];
    for a in 0..N_PAIRS {
        let iu = u.iter().enumerate().filter(|&(_, &x)| x == a).map(|(i, _)| i);
        let iv = v.iter().enumerate().filter(|&(_, &x)| x == a).map(|(i, _)| i);
        for (i, j) in iu.zip(iv) { out[j] = pu[i]; }
    }
    out
}

fn env_fidelity(pairs: &[usize], powers: &[f64]) -> f64 {
    let mut env = Env::new(EnvConfig { max_pulses: pairs.len(), ..EnvConfig::fong_wandzura() });
    env.reset();
    let mut r = 0.0;
    for (&k, &p) in pairs.iter().zip(powers) {
        r = env.step(Action::ApplyGate(Gate::new(k, p))).reward;
    }
    r
}

fn par_for<T: Send, F: Fn(usize) -> T + Sync>(n: usize, label: &str, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |x| x.get());
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let start = Instant::now();
    let step = (n / 100).max(1);
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (f, next, done) = (&f, &next, &done);
                s.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n { break; }
                        local.push((i, f(i)));
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if d % step == 0 || d == n {
                            let el = start.elapsed().as_secs_f64();
                            eprintln!("[{label}] {d}/{n} ({:.0}%)  {:.0}s elapsed, ~{:.0}s left",
                                100.0 * d as f64 / n as f64, el, el * (n - d) as f64 / d as f64);
                        }
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for (i, t) in parts.into_iter().flatten() { slots[i] = Some(t); }
    slots.into_iter().map(Option::unwrap).collect()
}

fn nines(f: f64) -> f64 { -(1.0 - f).max(1e-16).log10() }

fn wrap(p: f64) -> f64 {
    let w = p - 2.0 * (p / 2.0).round();
    if w <= -1.0 { w + 2.0 } else { w }
}

fn powers_str(x: &[f64]) -> String { x.iter().map(|&p| format!("{:.10}", wrap(p))).collect::<Vec<_>>().join(" ") }

struct Report { text: String }
impl Report {
    fn line(&mut self, s: impl AsRef<str>) {
        println!("{}", s.as_ref());
        self.text.push_str(s.as_ref());
        self.text.push('\n');
    }
}

fn histogram(rep: &mut Report, fs: &[f64]) {
    for thr in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 0.999, 0.9999, 0.99999, 0.999_999] {
        let c = fs.iter().filter(|&&f| f > thr).count();
        rep.line(format!("    F > {thr:<9}: {c:>6} / {} ({:.3}%)", fs.len(), 100.0 * c as f64 / fs.len() as f64));
    }
}

#[derive(Clone, Copy)]
struct Params { s1: usize, s2: usize, top: usize, iters: usize, limit: Option<usize>, seed: u64 }

fn parse_params(args: &[String]) -> Params {
    let mut p = Params { s1: 20, s2: 300, top: 1000, iters: 1500, limit: None, seed: 2026 };
    for a in args {
        let (k, v) = a.split_once('=').unwrap_or_else(|| panic!("expected key=value, got {a}"));
        match k {
            "s1" => p.s1 = v.parse().unwrap(),
            "s2" => p.s2 = v.parse().unwrap(),
            "top" => p.top = v.parse().unwrap(),
            "iters" => p.iters = v.parse().unwrap(),
            "limit" => p.limit = Some(v.parse().unwrap()),
            "seed" => p.seed = v.parse().unwrap(),
            _ => panic!("unknown parameter {k}"),
        }
    }
    p
}

fn verify(csv: &str) {
    let model = Model::new();
    let seqs = read_sequences(csv);
    println!("{} sequences, lengths {:?}", seqs.len(),
        seqs.iter().map(Vec::len).fold((usize::MAX, 0), |(a, b), l| (a.min(l), b.max(l))));
    let mut rng = StdRng::seed_from_u64(1);
    let (mut worst, mut worst_g): (f64, f64) = (0.0, 0.0);
    for _ in 0..200 {
        let s = &seqs[rng.gen_range(0..seqs.len())];
        let x: Vec<f64> = (0..s.len()).map(|_| rng.gen_range(-1.0..1.0)).collect();
        worst = worst.max((model.fidelity(s, &x) - env_fidelity(s, &x)).abs());
        let mut g = vec![0.0; s.len()];
        model.fid_grad(s, &x, &mut g);
        for k in 0..s.len() {
            let h = 1e-6;
            let (mut a, mut b) = (x.clone(), x.clone());
            a[k] += h;
            b[k] -= h;
            let fd = (model.fidelity(s, &a) - model.fidelity(s, &b)) / (2.0 * h);
            worst_g = worst_g.max((fd - g[k]).abs());
        }
    }
    println!("200 random dataset sequences, random powers:");
    println!("  max |F_reduced - F_env|  = {worst:.2e}");
    println!("  max |grad - finite diff| = {worst_g:.2e}");

    let fw = fw_cnot_gates();
    let (fw_pairs, fw_pow): (Vec<usize>, Vec<f64>) = fw.iter().map(|g| (g.pair(), g.p())).unzip();
    let matches: Vec<usize> = (0..seqs.len()).filter(|&i| equivalent(&seqs[i], &fw_pairs)).collect();
    println!("FW pairs {}\n  equivalent dataset rows: {matches:?}", letters(&fw_pairs));
    for &i in &matches {
        let x = carry_powers(&fw_pairs, &fw_pow, &seqs[i]);
        println!("  row {i}: {}\n    FW powers carried over: F_reduced {:.15}, F_env {:.15}",
            letters(&seqs[i]), model.fidelity(&seqs[i], &x), env_fidelity(&seqs[i], &x));
    }
    let dup = {
        let mut sorted = seqs.clone();
        sorted.sort();
        sorted.windows(2).filter(|w| w[0] == w[1]).count()
    };
    println!("literal duplicate rows: {dup}");
}

fn read_stage1(path: &str, seqs: &[Vec<usize>], starts: usize) -> Vec<Multi> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines.next().unwrap_or("").split(',').collect();
    let col = |name: &str| header.iter().position(|&h| h == name).unwrap_or_else(|| panic!("{path}: no column {name}"));
    let (c_row, c_f, c_starts, c_pairs, c_pow) = (col("row"), col("best_f"), col("starts"), col("pairs"), col("powers"));
    let c_hits = ["hits_f>0.9", "hits_f>0.95", "hits_f>0.99", "hits_f>0.9999"].map(|h| col(h));
    let mut out: Vec<Multi> = lines.enumerate().map(|(i, l)| {
        let f: Vec<&str> = l.split(',').collect();
        assert_eq!(f[c_row].parse::<usize>().unwrap(), i, "{path}: rows out of order");
        assert_eq!(f[c_starts].parse::<usize>().unwrap(), starts, "{path}: stage 1 used a different s1");
        Multi {
            best_f: f[c_f].parse().unwrap(),
            powers: f[c_pow].split_whitespace().map(|x| x.parse().unwrap()).collect(),
            hits: c_hits.map(|c| f[c].parse().unwrap()),
        }
    }).collect();
    assert!(out.len() >= seqs.len(), "{path}: {} rows for {} sequences", out.len(), seqs.len());
    out.truncate(seqs.len());
    for (i, l) in text.lines().skip(1).take(seqs.len()).enumerate() {
        assert_eq!(l.split(',').nth(c_pairs), Some(letters(&seqs[i]).as_str()), "{path}: row {i} is a different sequence");
    }
    out
}

fn run(csv: &str, outdir: &str, p: Params, stage1: Option<&str>) {
    let t_all = Instant::now();
    let model = Model::new();
    let mut seqs = read_sequences(csv);
    let total = seqs.len();
    if let Some(l) = p.limit { seqs.truncate(l); }
    let n = seqs.len();
    std::fs::create_dir_all(outdir).unwrap();
    let mut rep = Report { text: String::new() };
    let threads = std::thread::available_parallelism().map_or(1, |x| x.get());
    rep.line(format!("input {csv}: {total} sequences, using {n}"));
    rep.line(format!("params: stage-1 starts {}, stage-2 starts {}, stage-2 size {}, Adam steps {}, seed {}, threads {threads}",
        p.s1, p.s2, p.top, p.iters, p.seed));

    let fw_pairs: Vec<usize> = fw_cnot_gates().iter().map(|g| g.pair()).collect();
    let fw_idx = (0..n).find(|&i| equivalent(&seqs[i], &fw_pairs));
    rep.line(format!("FW sequence is dataset row {fw_idx:?}"));

    let t1 = Instant::now();
    let s1 = match stage1 {
        Some(path) => read_stage1(path, &seqs, p.s1),
        None => par_for(n, "stage 1", |i| multistart(&model, &seqs[i], p.s1, p.iters, &mut seq_rng(p.seed, i))),
    };
    let t1s = t1.elapsed().as_secs_f64();
    if stage1.is_none() {
        let mut w = std::io::BufWriter::new(std::fs::File::create(format!("{outdir}/stage1.csv")).unwrap());
        writeln!(w, "row,best_f,nines,starts,hits_f>0.9,hits_f>0.95,hits_f>0.99,hits_f>0.9999,pairs,powers").unwrap();
        for (i, r) in s1.iter().enumerate() {
            writeln!(w, "{i},{:.15},{:.2},{},{},{},{},{},{},{}", r.best_f, nines(r.best_f), p.s1,
                r.hits[0], r.hits[1], r.hits[2], r.hits[3], letters(&seqs[i]), powers_str(&r.powers)).unwrap();
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| s1[b].best_f.total_cmp(&s1[a].best_f));
    let fs1: Vec<f64> = s1.iter().map(|r| r.best_f).collect();
    rep.line(String::new());
    rep.line(match stage1 {
        Some(path) => format!("STAGE 1: {n} sequences x {} starts, loaded from {path}", p.s1),
        None => format!("STAGE 1: {n} sequences x {} starts = {} optimizer runs in {:.0}s ({:.2} ms wall per run)",
            p.s1, n * p.s1, t1s, 1e3 * t1s / (n * p.s1) as f64),
    });
    rep.line("  best F per sequence:");
    histogram(&mut rep, &fs1);
    let rate = |h: usize| 100.0 * s1.iter().map(|r| r.hits[h]).sum::<usize>() as f64 / (n * p.s1) as f64;
    rep.line(format!("  per-start rates over all starts: F>0.9 {:.3}%  F>0.95 {:.3}%  F>0.99 {:.3}%  F>0.9999 {:.4}%",
        rate(0), rate(1), rate(2), rate(3)));
    if let Some(i) = fw_idx {
        let rank = order.iter().position(|&j| j == i).unwrap() + 1;
        rep.line(format!("  FW row {i}: best F {:.10}, rank {rank} of {n}, hits {:?} of {} for F > {HIT_THR:?}",
            s1[i].best_f, s1[i].hits, p.s1));
    }

    if p.top == 0 || p.s2 == 0 {
        let shown: Vec<usize> = order.iter().copied().take(25).collect();
        let env_f = par_for(shown.len(), "env check", |j| env_fidelity(&seqs[shown[j]], &s1[shown[j]].powers));
        rep.line(String::new());
        rep.line("STAGE 2: skipped (top=0 or s2=0)");
        rep.line(String::new());
        rep.line("TOP 25 by stage-1 best F (rank, row, best F, nines, env F, stage-1 hits F>0.99 / F>0.9999, pairs):");
        for (rank, &i) in shown.iter().enumerate() {
            let fw = if Some(i) == fw_idx { "  <- FW" } else { "" };
            rep.line(format!("  {:>3}  {i:>5}  {:.12}  {:>4.1}  {:.12}  {:>3}/{:<3}  {}{fw}", rank + 1, s1[i].best_f,
                nines(s1[i].best_f), env_f[rank], s1[i].hits[2], s1[i].hits[3], letters(&seqs[i])));
        }
        rep.line(format!("\ntotal wall time {:.0}s", t_all.elapsed().as_secs_f64()));
        std::fs::write(format!("{outdir}/summary.txt"), &rep.text).unwrap();
        return;
    }

    let top: Vec<usize> = order[..p.top.min(n)].to_vec();
    let cutoff = top.last().map_or(f64::NAN, |&i| s1[i].best_f);
    let t2 = Instant::now();
    let s2 = par_for(top.len(), "stage 2", |j| {
        let i = top[j];
        multistart(&model, &seqs[i], p.s2, p.iters, &mut seq_rng(p.seed.wrapping_add(0x5EED_0002), i))
    });
    let t2s = t2.elapsed().as_secs_f64();
    let best: Vec<(f64, Vec<f64>)> = top.iter().zip(&s2)
        .map(|(&i, r)| if s1[i].best_f > r.best_f { (s1[i].best_f, s1[i].powers.clone()) } else { (r.best_f, r.powers.clone()) })
        .collect();
    let env_f = par_for(top.len(), "env check", |j| env_fidelity(&seqs[top[j]], &best[j].1));
    let max_dev = (0..top.len()).map(|j| (env_f[j] - best[j].0).abs()).fold(0.0, f64::max);
    let mut ord2: Vec<usize> = (0..top.len()).collect();
    ord2.sort_by(|&a, &b| best[b].0.total_cmp(&best[a].0));
    {
        let mut w = std::io::BufWriter::new(std::fs::File::create(format!("{outdir}/stage2.csv")).unwrap());
        writeln!(w, "rank,row,stage1_best_f,best_f,nines,env_f,stage2_starts,hits_f>0.9,hits_f>0.95,hits_f>0.99,hits_f>0.9999,pairs,powers").unwrap();
        for (rank, &j) in ord2.iter().enumerate() {
            let i = top[j];
            let h = s2[j].hits;
            writeln!(w, "{},{i},{:.15},{:.15},{:.2},{:.15},{},{},{},{},{},{},{}", rank + 1, s1[i].best_f, best[j].0,
                nines(best[j].0), env_f[j], p.s2, h[0], h[1], h[2], h[3], letters(&seqs[i]), powers_str(&best[j].1)).unwrap();
        }
    }
    let fs2: Vec<f64> = best.iter().map(|b| b.0).collect();
    rep.line(String::new());
    rep.line(format!("STAGE 2: top {} sequences (stage-1 best F >= {cutoff:.6}) x {} starts = {} runs in {:.0}s ({:.2} ms wall per run)",
        top.len(), p.s2, top.len() * p.s2, t2s, 1e3 * t2s / (top.len() * p.s2).max(1) as f64));
    rep.line("  best F per sequence (both stages):");
    histogram(&mut rep, &fs2);
    let improved = top.iter().zip(&s2).filter(|&(&i, r)| r.best_f > s1[i].best_f + 1e-9).count();
    rep.line(format!("  stage 2 improved {improved} of {} sequences", top.len()));
    rep.line(format!("  max |F_reduced - F_env| over the stage-2 bests: {max_dev:.2e}"));
    if let Some(i) = fw_idx {
        match top.iter().position(|&t| t == i) {
            Some(j) => {
                let rank = ord2.iter().position(|&k| k == j).unwrap() + 1;
                rep.line(format!("  FW row {i}: best F {:.12} ({:.1} nines), rank {rank}, stage-2 hits {:?} of {} for F > {HIT_THR:?}",
                    best[j].0, nines(best[j].0), s2[j].hits, p.s2));
            }
            None => rep.line(format!("  FW row {i} did not make stage 2")),
        }
    }
    rep.line(String::new());
    rep.line("TOP 25 (rank, row, best F, nines, env F, stage-2 hits F>0.99 / F>0.9999, pairs):");
    for (rank, &j) in ord2.iter().take(25).enumerate() {
        let i = top[j];
        let fw = if Some(i) == fw_idx { "  <- FW" } else { "" };
        rep.line(format!("  {:>3}  {i:>5}  {:.12}  {:>4.1}  {:.12}  {:>3}/{:<3}  {}{fw}", rank + 1, best[j].0, nines(best[j].0),
            env_f[j], s2[j].hits[2], s2[j].hits[3], letters(&seqs[i])));
    }
    rep.line(format!("\ntotal wall time {:.0}s", t_all.elapsed().as_secs_f64()));
    let mut summary = String::new();
    write!(summary, "{}", rep.text).unwrap();
    std::fs::write(format!("{outdir}/summary.txt"), summary).unwrap();
}

struct Cand { rank: usize, row: usize, f: f64, pairs: Vec<usize>, powers: Vec<f64> }

fn read_stage2(path: &str, min_f: f64) -> Vec<Cand> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut out = Vec::new();
    for l in text.lines().skip(1) {
        let c: Vec<&str> = l.split(',').collect();
        assert_eq!(c.len(), 13, "unexpected stage2.csv line: {l}");
        let f: f64 = c[3].parse().unwrap();
        if f <= min_f { continue; }
        let pairs = c[11].split_whitespace()
            .map(|w| NAMES.iter().position(|&n| n == w).unwrap_or_else(|| panic!("unknown pair {w}")))
            .collect();
        let powers = c[12].split_whitespace().map(|w| w.parse().unwrap()).collect();
        out.push(Cand { rank: c[0].parse().unwrap(), row: c[1].parse().unwrap(), f, pairs, powers });
    }
    out
}

fn deep(csv: &str, outdir: &str, args: &[String]) {
    let (mut starts, mut keep, mut refine, mut lr, mut min_f, mut seed) = (10_000usize, 32usize, 30_000usize, 0.01, 0.999, 7u64);
    for a in args {
        let (k, v) = a.split_once('=').unwrap_or_else(|| panic!("expected key=value, got {a}"));
        match k {
            "starts" => starts = v.parse().unwrap(),
            "keep" => keep = v.parse().unwrap(),
            "refine" => refine = v.parse().unwrap(),
            "lr" => lr = v.parse().unwrap(),
            "min_f" => min_f = v.parse().unwrap(),
            "seed" => seed = v.parse().unwrap(),
            _ => panic!("unknown parameter {k}"),
        }
    }
    let t_all = Instant::now();
    let model = Model::new();
    let cands = read_stage2(csv, min_f);
    let n = cands.len();
    let fw_pairs: Vec<usize> = fw_cnot_gates().iter().map(|g| g.pair()).collect();
    std::fs::create_dir_all(outdir).unwrap();
    let mut rep = Report { text: String::new() };
    rep.line(format!("{n} sequences with stage-2 best F > {min_f} (from {csv})"));
    rep.line(format!("each: {starts} new random starts x 1500 Adam steps (lr 0.05), then the best {keep} of them plus the \
        stage-2 best refined with {refine} Adam steps (lr {lr} -> 1e-5)"));

    const CHUNK: usize = 32;
    const THR: [f64; 4] = [0.99, 0.999, 0.9999, 0.99999];
    let t1 = Instant::now();
    let mut hits = Vec::new();
    let mut best_start = Vec::new();
    let mut jobs: Vec<(usize, Vec<f64>)> = Vec::new();
    for c0 in (0..n).step_by(CHUNK) {
        let c1 = (c0 + CHUNK).min(n);
        let label = format!("starts, sequences {}-{c1} of {n}", c0 + 1);
        let runs = par_for((c1 - c0) * starts, &label, |j| {
            let job = c0 * starts + j;
            let mut rng = seq_rng(seed, job);
            let pairs = &cands[job / starts].pairs;
            let init: Vec<f64> = (0..pairs.len()).map(|_| rng.gen_range(-1.0..1.0)).collect();
            polish(&model, pairs, &init, 1500)
        });
        for c in c0..c1 {
            let rs = &runs[(c - c0) * starts..(c - c0 + 1) * starts];
            let mut idx: Vec<usize> = (0..starts).collect();
            idx.sort_by(|&a, &b| rs[b].0.total_cmp(&rs[a].0));
            hits.push(THR.map(|t| rs.iter().filter(|r| r.0 > t).count()));
            best_start.push(rs[idx[0]].0);
            jobs.push((c, cands[c].powers.clone()));
            for &k in idx.iter().take(keep) { jobs.push((c, rs[k].1.clone())); }
        }
    }
    let t1s = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let refined = par_for(jobs.len(), "refine", |j| polish_lr(&model, &cands[jobs[j].0].pairs, &jobs[j].1, refine, lr));
    let t2s = t2.elapsed().as_secs_f64();

    rep.line(format!("{} start runs in {t1s:.0}s, {} refinements in {t2s:.0}s", n * starts, jobs.len()));
    rep.line(String::new());
    rep.line(format!("{:>4} {:>5} {:>14} {:>5} {:>5} {:>6} {:>7} {:>14} {:>14} {:>5} {:>9} {:>14}  refined values (count)",
        "rank", "row", "stage-2 F", ">.99", ">.999", ">.9999", ">.99999", "best new start", "refined F", "nines", "|grad|", "env F"));
    let mut w = std::io::BufWriter::new(std::fs::File::create(format!("{outdir}/deep.csv")).unwrap());
    writeln!(w, "rank,row,is_fw,stage2_f,new_starts,hits_f>0.99,hits_f>0.999,hits_f>0.9999,hits_f>0.99999,best_new_start_f,\
        refined_f,nines,grad_norm,env_f,refined_values,pairs,powers").unwrap();
    for c in 0..n {
        let mut mine: Vec<&(f64, Vec<f64>)> = jobs.iter().zip(&refined).filter(|((ci, _), _)| *ci == c).map(|(_, r)| r).collect();
        mine.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (bf, bx) = (mine[0].0, &mine[0].1);
        let pairs = &cands[c].pairs;
        let mut g = vec![0.0; pairs.len()];
        model.fid_grad(pairs, bx, &mut g);
        let gnorm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        let ef = env_fidelity(pairs, bx);
        let mut groups: Vec<(f64, usize)> = Vec::new();
        for r in &mine {
            match groups.last_mut() {
                Some((v, k)) if *v - r.0 < 1e-9 => *k += 1,
                _ => groups.push((r.0, 1)),
            }
        }
        let vals = groups.iter().take(4).map(|(v, k)| format!("{v:.10}(x{k})")).collect::<Vec<_>>().join(" ");
        let is_fw = equivalent(pairs, &fw_pairs);
        let h = hits[c];
        rep.line(format!("{:>4} {:>5} {:>14.10} {:>5} {:>5} {:>6} {:>7} {:>14.10} {:>14.12} {:>5.1} {:>9.1e} {:>14.12}  {vals}{}",
            cands[c].rank, cands[c].row, cands[c].f, h[0], h[1], h[2], h[3], best_start[c], bf, nines(bf), gnorm, ef,
            if is_fw { "  <- FW" } else { "" }));
        writeln!(w, "{},{},{is_fw},{:.15},{starts},{},{},{},{},{:.15},{:.15},{:.2},{:.3e},{:.15},{vals},{},{}",
            cands[c].rank, cands[c].row, cands[c].f, h[0], h[1], h[2], h[3], best_start[c], bf, nines(bf), gnorm, ef,
            letters(pairs), powers_str(bx)).unwrap();
    }
    rep.line(format!("\ntotal wall time {:.0}s", t_all.elapsed().as_secs_f64()));
    std::fs::write(format!("{outdir}/deep_summary.txt"), &rep.text).unwrap();
}

const CODE_COLUMNS: [usize; 8] = [0, 1, 2, 3, 7, 10, 13, 16];

fn cfmt(z: dfs_cnot_env::C64) -> String {
    if z.norm() < 5e-5 { format!("{:^17}", "0") } else { format!("{:+.4} {:+.4}i", z.re, z.im) }
}

fn best_of_deep(path: &str) -> (String, String, Vec<usize>, Vec<f64>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap().split(',').collect();
    let col = |name: &str| head.iter().position(|&h| h == name).unwrap_or_else(|| panic!("no column {name} in {path}"));
    let (c_row, c_f, c_pairs, c_pow) = (col("row"), col("refined_f"), col("pairs"), col("powers"));
    let best = lines
        .map(|l| l.split(',').map(str::to_string).collect::<Vec<_>>())
        .max_by(|a, b| a[c_f].parse::<f64>().unwrap().total_cmp(&b[c_f].parse::<f64>().unwrap()))
        .unwrap();
    let pairs = best[c_pairs].split_whitespace().map(|w| NAMES.iter().position(|&n| n == w).unwrap()).collect();
    let powers = best[c_pow].split_whitespace().map(|w| w.parse().unwrap()).collect();
    (best[c_row].clone(), best[c_f].clone(), pairs, powers)
}

fn code_columns() -> dfs_cnot_env::Matrix {
    use dfs_cnot_env::operation::{angular_momentum_basis, Coupling};
    let basis = angular_momentum_basis(&[Coupling::S23, Coupling::S12]);
    dfs_cnot_env::Matrix::from_fn(dfs_cnot_env::DIM, 8, |r, c| basis[(r, CODE_COLUMNS[c])])
}
fn code_matrix(w: &dfs_cnot_env::Matrix, pairs: &[usize], powers: &[f64]) -> dfs_cnot_env::Matrix {
    use dfs_cnot_env::{Matrix, DIM};
    let u = pairs.iter().zip(powers).fold(Matrix::identity(DIM, DIM), |u, (&k, &p)| &Gate::new(k, p).unitary() * &u);
    w.adjoint() * &u * w
}

fn structure(paths: &[String]) {
    use dfs_cnot_env::operation::{embed_two_qubit_operator, heisenberg_exchange};
    use dfs_cnot_env::{Matrix, C64, DIM, N_QUBITS};
    let w = code_columns();
    let sdot = |i: usize, j: usize| embed_two_qubit_operator(&heisenberg_exchange(), i, j, N_QUBITS);
    let eye_c = |x: f64| move |r: usize, c: usize| if r == c { C64::new(x, 0.0) } else { C64::new(0.0, 0.0) };
    let singlet = |i: usize, j: usize| { let h = sdot(i, j); Matrix::from_fn(DIM, DIM, |r, c| eye_c(0.25)(r, c) - h[(r, c)]) };
    let spin_sq = |set: &[usize]| {
        let hs: Vec<Matrix> = (0..set.len()).flat_map(|a| (a + 1..set.len()).map(move |b| (a, b)))
            .map(|(a, b)| sdot(set[a], set[b])).collect();
        Matrix::from_fn(DIM, DIM, |r, c| eye_c(0.75 * set.len() as f64)(r, c) + hs.iter().map(|h| h[(r, c)] * 2.0).sum::<C64>())
    };
    let expect = |m: &Matrix, c: usize| {
        let mw = m * &w;
        (0..DIM).map(|r| w[(r, c)].conj() * mw[(r, c)]).sum::<C64>().re
    };
    let (p_a, p_b) = (singlet(1, 2), singlet(3, 4));
    let (s_no_a3, s_no_b3) = (spin_sq(&[1, 2, 3, 4, 5]), spin_sq(&[0, 1, 2, 3, 4]));
    println!("1. Code states (columns of W). S5 = total spin of A2 A1 B1 B2 B3 (all but A3); S5' = all but B3.");
    println!("   S5^2 = s(s+1): 0.75 for s = 1/2, 3.75 for s = 3/2. 'w(3/2)' = weight on s = 3/2 = (<S5^2> - 0.75) / 3.");
    println!("   {:<14} {:>12} {:>12} {:>9} {:>8} {:>9} {:>8}", "state", "P(A1A2 sing)", "P(B1B2 sing)", "<S5^2>", "w(3/2)", "<S5'^2>", "w'(3/2)");
    for c in 0..8 {
        let (blk, ct) = if c < 4 { ("S=0", c) } else { ("S=1", c - 4) };
        let (s5, s5b) = (expect(&s_no_a3, c), expect(&s_no_b3, c));
        println!("   {blk} |c t>=|{}{}> {:>12.6} {:>12.6} {:>9.6} {:>8.4} {:>9.6} {:>8.4}", ct / 2, ct % 2,
            expect(&p_a, c), expect(&p_b, c), s5, (s5 - 0.75) / 3.0, s5b, (s5b - 0.75) / 3.0);
    }

    let corner = |b: &Matrix, set: &[usize]| {
        let mut m: f64 = 0.0;
        for &r in set { for &c in set { m = m.max((b[(r, c)] - b[(4 + r, 4 + c)]).norm()); } }
        m
    };
    let (c0, t0, all): (&[usize], &[usize], &[usize]) = (&[0, 1], &[0, 2], &[0, 1, 2, 3]);
    println!("\n2. 300 random length-22 sequences per kind, random powers p ~ U(-1,1). Max |B0 - B1| entry:");
    println!("   {:<30} {:>16} {:>16} {:>22}", "kind", "control=0 corner", "target=0 corner", "whole 4x4 (min..max)");
    let mut rng = StdRng::seed_from_u64(11);
    for (name, alphabet, need) in [("never A3A2 (pairs 1-4)", vec![1, 2, 3, 4], None), ("uses A3A2", vec![0, 1, 2, 3, 4], Some(0)),
        ("never B2B3 (pairs 0-3)", vec![0, 1, 2, 3], None), ("uses B2B3", vec![0, 1, 2, 3, 4], Some(4))] {
        let (mut wc, mut wt, mut lo, mut hi) = (0.0f64, 0.0f64, f64::MAX, 0.0f64);
        for _ in 0..300 {
            let seq = loop {
                let mut s: Vec<usize> = Vec::new();
                while s.len() < 22 {
                    let k = alphabet[rng.gen_range(0..alphabet.len())];
                    if s.last() != Some(&k) { s.push(k); }
                }
                if need.is_none_or(|q| s.contains(&q)) { break s; }
            };
            let x: Vec<f64> = (0..22).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let b = code_matrix(&w, &seq, &x);
            wc = wc.max(corner(&b, c0));
            wt = wt.max(corner(&b, t0));
            let a = corner(&b, all);
            lo = lo.min(a);
            hi = hi.max(a);
        }
        println!("   {name:<30} {wc:>16.2e} {wt:>16.2e} {:>13.2e} .. {hi:.2e}", lo);
    }

    println!("\n3. Best circuits:");
    for path in paths {
        let (row, f, pairs, powers) = best_of_deep(path);
        let b = code_matrix(&w, &pairs, &powers);
        println!("   length {} row {row} (F {f}), uses A3A2: {:<5}  max |B0 - B1|: control=0 corner {:.1e}, target=0 corner {:.1e}, whole {:.1e}",
            pairs.len(), pairs.contains(&0), corner(&b, c0), corner(&b, t0), corner(&b, all));
    }
}

fn blocks(out: &str, paths: &[String]) {
    use dfs_cnot_env::C64;
    let w = code_columns();
    let l = dfs_cnot_env::reward::cnot();
    let model = Model::new();
    let mut rep = Report { text: String::new() };
    rep.line("Code blocks W^H U W of each best circuit in the angular-momentum basis (env basis, CODE_COLUMNS).");
    rep.line("Rows/columns in logical order (control, target) = 00, 01, 10, 11. Target CNOT swaps 10 <-> 11.");
    for path in paths {
        let (row, f_written, pairs, powers) = best_of_deep(path);
        let b = code_matrix(&w, &pairs, &powers);
        let mut cross: f64 = 0.0;
        for r in 0..8 { for c in 0..8 { if (r < 4) != (c < 4) { cross = cross.max(b[(r, c)].norm()); } } }
        rep.line(String::new());
        rep.line("=".repeat(100));
        rep.line(format!("length {}: row {row} from {path}", pairs.len()));
        rep.line(format!("  pairs  {}", letters(&pairs)));
        rep.line(format!("  powers {}", powers_str(&powers)));
        let mut zs = [C64::new(0.0, 0.0); 2];
        for (i, (name, o)) in [("B0: S = 0 block", 0usize), ("B1: S = 1, S_z = -1 block", 4)].into_iter().enumerate() {
            let mut z = C64::new(0.0, 0.0);
            for r in 0..4 { for c in 0..4 { z += l[(r, c)].conj() * b[(o + r, o + c)]; } }
            zs[i] = z;
            let ph = C64::from_polar(1.0, -z.arg());
            let mut dist: f64 = 0.0;
            for r in 0..4 { for c in 0..4 { dist = dist.max((b[(o + r, o + c)] * ph - l[(r, c)]).norm()); } }
            let kept: Vec<String> = (0..4).map(|c| format!("{:.6}", (0..4).map(|r| b[(o + r, o + c)].norm_sqr()).sum::<f64>())).collect();
            rep.line(String::new());
            rep.line(format!("  {name}:  |tr(L^H B)| = {:.10}  (4 = perfect), block phase arg tr(L^H B) = {:+.6} rad", z.norm(), z.arg()));
            rep.line("    as computed:".to_string());
            for r in 0..4 { rep.line(format!("      [ {} ]", (0..4).map(|c| cfmt(b[(o + r, o + c)])).collect::<Vec<_>>().join("  "))); }
            rep.line("    times e^{-i arg tr(L^H B)} (compare with CNOT):".to_string());
            for r in 0..4 { rep.line(format!("      [ {} ]", (0..4).map(|c| cfmt(b[(o + r, o + c)] * ph)).collect::<Vec<_>>().join("  "))); }
            rep.line(format!("    max entry |phase-aligned B - CNOT| = {dist:.2e};  probability kept in code space per input 00,01,10,11: {}", kept.join(" ")));
        }
        let f = (zs[0].norm() + zs[1].norm()) / 8.0;
        rep.line(String::new());
        rep.line(format!("  F = (|tr L^H B0| + |tr L^H B1|)/8 = {f:.12}   (deep.csv refined F {}, reduced model {:.12}, env {:.12})",
            f_written, model.fidelity(&pairs, &powers), env_fidelity(&pairs, &powers)));
        rep.line(format!("  relative phase between blocks arg(tr B1) - arg(tr B0) = {:+.6} rad;  max |S=0/S=1 cross entry| = {cross:.1e}",
            zs[1].arg() - zs[0].arg()));
    }
    std::fs::write(out, &rep.text).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("verify") => verify(&args[2]),
        Some("run") => {
            let (s1, rest): (Vec<String>, Vec<String>) = args[4..].iter().cloned().partition(|a| a.starts_with("stage1="));
            let stage1 = s1.last().map(|a| a["stage1=".len()..].to_string());
            run(&args[2], &args[3], parse_params(&rest), stage1.as_deref())
        }
        Some("deep") => deep(&args[2], &args[3], &args[4..]),
        Some("blocks") => blocks(&args[2], &args[3..]),
        Some("structure") => structure(&args[2..]),
        Some("insert") => insert::run(&args[2], &args[3..]),
        _ => eprintln!("usage: palindrome_opt verify <csv> | run <csv> <outdir> [s1=] [s2=] [top=] [iters=] [limit=] [seed=] \
            | deep <stage2.csv> <outdir> [starts=] [keep=] [refine=] [lr=] [min_f=] [seed=] \
            | insert <outdir> <results_dir>... [top=25]"),
    }
}
