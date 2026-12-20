use crate::{Matrix, N_PAIRS, N_QUBITS};

use crate::operation::{embed_two_qubit_unitary, heisenberg_exchange};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gate {
    pair: usize,
    p: f64,
}

impl Gate {
    
    pub fn new(pair: usize, p:f64) -> Self {
        assert!(pair < N_PAIRS, "pair {pair} out of range for {N_QUBITS} qubits");
        assert!(p.is_finite(), "power must be finite, got {p}");
        Self{pair, p: wrap_power(p)}
    }

    pub fn pair(&self) -> usize {
        self.pair
    }

    pub fn p(&self) -> f64 {
        self.p
    }

    pub fn qubits(&self) -> (usize, usize) {
        (self.pair, self.pair + 1)
    }

    pub fn unitary(&self) -> Matrix {
        let(i, j) = self.qubits();
        embed_two_qubit_unitary(&heisenberg_exchange(), self.p, i, j, N_QUBITS)
    }

}

pub fn wrap_power(p: f64) -> f64 {
    let w = p-2.0*(p/2.0).round();
    if w <= -1.0 {w + 2.0} else {w}
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    ApplyGate(Gate),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ZERO_ONE;

    #[test]
    fn wrap_power_range() {
        assert_eq!(Gate::new(0, 0.3).p(), 0.3);
        assert_eq!(Gate::new(0, 1.5).p(), -0.5);
        assert_eq!(Gate::new(0, -1.0).p(), 1.0);
        for p in [-7.3, -3.0, 2.0, 4.9, 1e6] {
            let w = Gate::new(0, p).p();
            assert!(w > -1.0 && w <= 1.0, "{p} wrapped to {w}");
        }
    }

    #[test]
    fn power_plus_two_phase() {
        let h = heisenberg_exchange();
        let u = embed_two_qubit_unitary(&h, 0.37, 1, 2, N_QUBITS);
        let shifted = embed_two_qubit_unitary(&h, 2.37, 1, 2, N_QUBITS);
        for r in 0..u.nrows() {
            for c in 0..u.ncols() {
                assert!((shifted[(r, c)] + ZERO_ONE * u[(r, c)]).norm() < 1e-12);
            }
        }
    }

    #[test]
    #[should_panic(expected = "finite")]
    fn nan_power_panics() {
        Gate::new(0, f64::NAN);
    }
}
