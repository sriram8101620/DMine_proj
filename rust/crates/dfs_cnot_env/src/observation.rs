use crate::{
    Matrix, 
    DIM,
    N_PAIRS,
    action::Gate,
    state::{
        LogicalQubit, 
        State,
    }
};


const BLOCK_COLUMNS: [&[usize]; 4] = [
    &[0, 1, 2, 3, 4],
    &[7, 10, 13, 16, 19, 22, 25, 28, 31],
    &[36, 41, 46, 51, 56],
    &[57, 58, 59, 60, 61, 62, 63],
];

pub fn observation_len(max_pulses: usize) -> usize {
    2*(5*5 + 9*9 + 5*5 + 7*7) + 2*3 + 1 + N_PAIRS + (N_PAIRS + 1) * max_pulses
}

#[derive(Debug, Clone)]
pub struct Observation {
    pub blocks: [Matrix; 4],
    pub logical_qubits: [LogicalQubit; 2],
    pub n_pulses: usize,
    pub max_pulses: usize,
    pub allowed_pairs: [bool; N_PAIRS],
    pub circuit_sequence: Vec<Gate>,
}


impl Observation {
    pub fn new(state: &State) -> Self {
        let v = state.basis();
        let columns = BLOCK_COLUMNS.concat();
        let w = Matrix::from_fn(DIM, columns.len(), |r, c| v[(r, columns[c])]);
        let projected = w.adjoint() * &state.unitary * &w;
        let mut start = 0;
        let blocks = BLOCK_COLUMNS.map(|block| {
            let n = block.len();
            let b = projected.as_ref().submatrix(start, start, n, n).to_owned();
            start += n;
            b
        });
        
        Self {
            blocks,
            logical_qubits: state.logical_qubits,
            n_pulses: state.n_pulses(),
            max_pulses: state.max_pulses,
            allowed_pairs: state.allowed_pairs(),
            circuit_sequence: state.circuit_sequence.clone(),
        }
    }

    pub fn flatten(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(observation_len(self.max_pulses));
        for b in &self.blocks {
            for r in 0..b.nrows() {
                for c in 0..b.ncols() {
                    out.extend([b[(r, c)].re, b[(r, c)].im]);
                }
            }
        }
        for q in &self.logical_qubits {
            out.extend([f64::from(q.s_tot()) / 2.0, f64::from(q.s_z()) / 2.0, f64::from(q.coupling() as u8)]);
        }
        out.push(self.n_pulses as f64 / self.max_pulses as f64);
        out.extend(self.allowed_pairs.map(f64::from));
        for slot in 0..self.max_pulses {
            let mut encoded = [0.0; N_PAIRS + 1];
            if let Some(g) = self.circuit_sequence.get(slot) {
                encoded[g.pair()] = 1.0;
                encoded[N_PAIRS] = g.p();
            }
            out.extend(encoded);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{Action, Gate};
    use crate::env::{Env, EnvConfig};

    fn max_abs_diff_from_identity(m: &Matrix) -> f64 {
        let id = Matrix::identity(m.nrows(), m.ncols());
        let mut d: f64 = 0.0;
        for r in 0..m.nrows() { for c in 0..m.ncols() { d = d.max((m[(r, c)] - id[(r, c)]).norm()); } }
        d
    }

    #[test]
    fn identity_blocks() {
        let obs = Env::new(EnvConfig::fong_wandzura()).reset();
        for b in &obs.blocks {
            assert!(max_abs_diff_from_identity(b) < 1e-12);
        }
        assert_eq!(obs.flatten().len(), observation_len(obs.max_pulses));
    }

    #[test]
    fn blocks_unitary() {
        let mut env = Env::new(EnvConfig::fong_wandzura());
        let mut obs = env.reset();
        for (pair, p) in [(0, 0.31), (2, -0.47), (4, 0.83), (1, 0.12), (3, -0.66), (0, 0.58)] {
            obs = env.step(Action::ApplyGate(Gate::new(pair, p))).observation;
        }
        for b in &obs.blocks {
            assert!(max_abs_diff_from_identity(&(b.adjoint() * b)) < 1e-12);
            assert!(max_abs_diff_from_identity(b) > 1e-3);
        }
    }

    #[test]
    fn flatten_tail() {
        let mut env = Env::new(EnvConfig::fong_wandzura());
        env.reset();
        env.step(Action::ApplyGate(Gate::new(2, 0.5)));
        let obs = env.step(Action::ApplyGate(Gate::new(0, -0.25))).observation;
        let flat = obs.flatten();
        let tail = &flat[flat.len() - N_PAIRS - (N_PAIRS + 1) * obs.max_pulses..];
        let (mask, slots) = tail.split_at(N_PAIRS);
        assert_eq!(mask, &[0.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(&slots[..12], &[0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, -0.25]);
        assert!(slots[12..].iter().all(|&x| x == 0.0));
    }
}
