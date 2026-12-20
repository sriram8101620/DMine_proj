use crate::{Matrix, DIM, ONE_ZERO, ZERO_ZERO};
use crate::state::State;

pub struct Target {
    physical: Matrix,
    logical: Matrix,
}

impl Target {

    pub fn new(physical: Matrix, logical: Matrix) -> Self {
        assert!(physical.nrows() == DIM && physical.ncols() == DIM,
            "physical target must be {DIM}x{DIM}, got {}x{}", physical.nrows(), physical.ncols());
        assert!(logical.nrows() == 4 && logical.ncols() == 4,
            "logical target must be 4x4, got {}x{}", logical.nrows(), logical.ncols());
        Self { physical, logical }
    }

    pub fn identity() -> Self {
        Self::new(Matrix::identity(DIM, DIM), Matrix::identity(4, 4))
    }

    pub fn physical(&self) -> &Matrix {
        &self.physical
    }

    pub fn logical(&self) -> &Matrix {
        &self.logical
    }

    pub fn n_qubits(&self) -> usize {
        self.physical.nrows().trailing_zeros() as usize
    }

}


pub fn cnot() -> Matrix {
    Matrix::from_fn(4, 4, |r, c| {
        let swapped = |k: usize| if k >= 2 { k ^ 1 } else { k };
        if r == swapped(c) { ONE_ZERO } else { ZERO_ZERO }
    })
}

const CODE_COLUMNS: [usize; 8] = [0, 1, 2, 3, 7, 10, 13, 16];

pub fn fidelity(state: &State, target: &Target) -> f64 {
    let v = state.basis();
    let w = Matrix::from_fn(DIM, CODE_COLUMNS.len(), |r, c| v[(r, CODE_COLUMNS[c])]);
    let blocks = w.adjoint() * &state.unitary * &w;
    let l = target.logical();
    let overlap = |o: usize| {
        let mut sum = ZERO_ZERO;
        for r in 0..4 {
            for c in 0..4 {
                sum += l[(r, c)].conj() * blocks[(o + r, o + c)];
            }
        }
        sum
    };
    (overlap(0).norm() + overlap(4).norm()) / 8.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::Action;
    use crate::fw_target::fw_cnot_gates;
    use crate::operation::Coupling;
    use crate::state::LogicalQubit;
    use crate::transition::step;

    fn initial() -> State {
        State::initial([LogicalQubit::new(Coupling::S23, 1, 1), LogicalQubit::new(Coupling::S12, 1, -1)], 22)
    }

    #[test]
    fn fw_fidelity_one() {
        let mut state = initial();
        for gate in fw_cnot_gates() {
            state = step(&state, Action::ApplyGate(gate), &Target::identity()).next;
        }
        assert!((fidelity(&state, &Target::fong_wandzura()) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn identity_fidelity_half() {
        let target = Target::new(Matrix::identity(DIM, DIM), cnot());
        assert!((fidelity(&initial(), &target) - 0.5).abs() < 1e-12);
    }
}
