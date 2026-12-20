use std::f64::consts::PI;

use dfs_cnot_env::operation::{angular_momentum_basis, embed_two_qubit_operator, heisenberg_exchange, Coupling};
use dfs_cnot_env::reward::cnot;
use dfs_cnot_env::{Matrix, C64, DIM, N_PAIRS, N_QUBITS};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const Z: C64 = C64::new(0.0, 0.0);
type M<const N: usize> = [[C64; N]; N];

fn zero<const N: usize>() -> M<N> { [[Z; N]; N] }
fn eye<const N: usize>() -> M<N> {
    let mut m = zero();
    for (i, row) in m.iter_mut().enumerate() { row[i] = C64::new(1.0, 0.0); }
    m
}
fn mul<const N: usize>(a: &M<N>, b: &M<N>) -> M<N> {
    let mut c = zero::<N>();
    for i in 0..N {
        for k in 0..N {
            let aik = a[i][k];
            if aik == Z { continue; }
            for j in 0..N { c[i][j] += aik * b[k][j]; }
        }
    }
    c
}
fn axpy<const N: usize>(a: &M<N>, s: C64, b: &M<N>) -> M<N> {
    let mut c = *a;
    for i in 0..N { for j in 0..N { c[i][j] += s * b[i][j]; } }
    c
}
fn tr_mul<const N: usize>(a: &M<N>, b: &M<N>) -> C64 {
    let mut s = Z;
    for i in 0..N { for j in 0..N { s += a[i][j] * b[j][i]; } }
    s
}
fn tr<const N: usize>(a: &M<N>) -> C64 { (0..N).map(|i| a[i][i]).sum() }
fn phase(p: f64) -> C64 { C64::from_polar(1.0, PI * p) }

struct Block<const N: usize> {
    proj: [M<N>; N_PAIRS],
    m: M<N>,
}

impl<const N: usize> Block<N> {
    fn new(v: &Matrix, cols: [usize; N], l: &Matrix) -> Self {
        let vb = Matrix::from_fn(DIM, N, |r, c| v[(r, cols[c])]);
        let proj = std::array::from_fn(|k| {
            let h = embed_two_qubit_operator(&heisenberg_exchange(), k, k + 1, N_QUBITS);
            let p = Matrix::from_fn(DIM, DIM, |r, c| if r == c { C64::new(0.25, 0.0) } else { Z } - h[(r, c)]);
            let pv = &p * &vb;
            let pb = vb.adjoint() * &pv;
            let resid = &pv - &vb * &pb;
            let mut err: f64 = 0.0;
            for r in 0..DIM { for c in 0..N { err = err.max(resid[(r, c)].norm()); } }
            assert!(err < 1e-10, "block not invariant under pair {k}: {err}");
            let mut out = zero::<N>();
            for r in 0..N { for c in 0..N { out[r][c] = pb[(r, c)]; } }
            let sq = mul(&out, &out);
            for r in 0..N { for c in 0..N { assert!((sq[r][c] - out[r][c]).norm() < 1e-10, "not a projector"); } }
            out
        });
        let mut m = zero::<N>();
        for r in 0..4 { for c in 0..4 { m[c][r] = l[(r, c)].conj(); } }
        Self { proj, m }
    }

    fn z(&self, pairs: &[usize], powers: &[f64]) -> C64 {
        let mut f = eye::<N>();
        for (&k, &p) in pairs.iter().zip(powers) {
            let pf = mul(&self.proj[k], &f);
            f = axpy(&f, phase(p) - 1.0, &pf);
        }
        tr_mul(&self.m, &f)
    }

    fn z_grad(&self, pairs: &[usize], powers: &[f64], grad: &mut [C64]) -> C64 {
        let n = pairs.len();
        let mut fwd: Vec<M<N>> = Vec::with_capacity(n + 1);
        fwd.push(eye());
        for k in 0..n {
            let pf = mul(&self.proj[pairs[k]], &fwd[k]);
            fwd.push(axpy(&fwd[k], phase(powers[k]) - 1.0, &pf));
        }
        let mut r = self.m;
        for k in (0..n).rev() {
            let rp = mul(&r, &self.proj[pairs[k]]);
            grad[k] = C64::new(0.0, PI) * phase(powers[k]) * tr_mul(&rp, &fwd[k]);
            r = axpy(&r, phase(powers[k]) - 1.0, &rp);
        }
        tr(&r)
    }
}

pub struct Model { b0: Block<5>, b1: Block<9> }

impl Model {
    pub fn new() -> Self {
        let v = angular_momentum_basis(&[Coupling::S23, Coupling::S12]);
        let l = cnot();
        Self { b0: Block::new(v, [0, 1, 2, 3, 4], &l), b1: Block::new(v, [7, 10, 13, 16, 19, 22, 25, 28, 31], &l) }
    }

    pub fn fidelity(&self, pairs: &[usize], powers: &[f64]) -> f64 {
        (self.b0.z(pairs, powers).norm() + self.b1.z(pairs, powers).norm()) / 8.0
    }

    pub fn fid_grad(&self, pairs: &[usize], powers: &[f64], g: &mut [f64]) -> f64 {
        let n = pairs.len();
        let mut g0 = vec![Z; n];
        let mut g1 = vec![Z; n];
        let z0 = self.b0.z_grad(pairs, powers, &mut g0);
        let z1 = self.b1.z_grad(pairs, powers, &mut g1);
        let (a0, a1) = (z0.norm().max(1e-300), z1.norm().max(1e-300));
        for k in 0..n {
            g[k] = ((z0.conj() * g0[k]).re / a0 + (z1.conj() * g1[k]).re / a1) / 8.0;
        }
        (z0.norm() + z1.norm()) / 8.0
    }
}

pub fn polish(model: &Model, pairs: &[usize], init: &[f64], iters: usize) -> (f64, Vec<f64>) {
    polish_lr(model, pairs, init, iters, 0.05)
}

pub fn polish_lr(model: &Model, pairs: &[usize], init: &[f64], iters: usize, lr0: f64) -> (f64, Vec<f64>) {
    let n = pairs.len();
    let (b1, b2, eps, lr_min) = (0.9, 0.999, 1e-12, 1e-5);
    let mut x = init.to_vec();
    let (mut m, mut v, mut g) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut best_f, mut best_x) = (f64::MIN, x.clone());
    for t in 1..=iters {
        let f = model.fid_grad(pairs, &x, &mut g);
        if f > best_f { best_f = f; best_x.clone_from(&x); }
        if 1.0 - f < 1e-13 { break; }
        let lr = lr_min + 0.5 * (lr0 - lr_min) * (1.0 + (PI * t as f64 / iters as f64).cos());
        for k in 0..n {
            m[k] = b1 * m[k] + (1.0 - b1) * g[k];
            v[k] = b2 * v[k] + (1.0 - b2) * g[k] * g[k];
            let mh = m[k] / (1.0 - b1.powi(t as i32));
            let vh = v[k] / (1.0 - b2.powi(t as i32));
            x[k] += lr * mh / (vh.sqrt() + eps);
        }
    }
    (best_f, best_x)
}

pub const HIT_THR: [f64; 4] = [0.9, 0.95, 0.99, 0.9999];

pub struct Multi {
    pub best_f: f64,
    pub powers: Vec<f64>,
    pub hits: [usize; 4],
}

pub fn multistart(model: &Model, pairs: &[usize], starts: usize, iters: usize, rng: &mut StdRng) -> Multi {
    let mut out = Multi { best_f: f64::MIN, powers: vec![0.0; pairs.len()], hits: [0; 4] };
    for _ in 0..starts {
        let init: Vec<f64> = (0..pairs.len()).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let (f, x) = polish(model, pairs, &init, iters);
        for (h, &thr) in out.hits.iter_mut().zip(&HIT_THR) { if f > thr { *h += 1; } }
        if f > out.best_f { out.best_f = f; out.powers = x; }
    }
    out
}

pub fn seq_rng(seed: u64, i: usize) -> StdRng {
    StdRng::seed_from_u64(seed ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}
