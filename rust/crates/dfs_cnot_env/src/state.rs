use crate::{Matrix, DIM, N_PAIRS};
use crate::action::Gate;
use crate::operation::{angular_momentum_basis, Coupling};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalQubit {
    coupling: Coupling,
    s_tot: u8,
    s_z: i8,
}

impl LogicalQubit {
    pub fn new(coupling: Coupling, s_tot: u8, s_z: i8) -> Self {
        assert!(s_tot == 1 || s_tot == 3, "twice S_tot of a 3-qubit block must be 1 or 3, got {s_tot}");
        assert!(s_z.unsigned_abs() <= s_tot && s_z % 2 != 0, "twice S_z must be odd with |S_z| <= S_tot, got {s_z} for S_tot {s_tot}");
        Self { coupling, s_tot, s_z }
    }

    pub fn coupling(&self) -> Coupling {
        self.coupling
    }

    pub fn s_tot(&self) -> u8 {
        self.s_tot
    }

    pub fn s_z(&self) -> i8 {
        self.s_z
    }
}

#[derive(Debug, Clone)]
pub struct State {
    pub logical_qubits: [LogicalQubit; 2],
    pub unitary: Matrix,
    pub circuit_sequence: Vec<Gate>,
    pub max_pulses: usize,
}

impl State {
    pub fn initial(logical_qubits: [LogicalQubit; 2], max_pulses: usize) -> Self {
        assert!(max_pulses > 0, "an episode needs at least one pulse");
        Self { logical_qubits, unitary: Matrix::identity(DIM, DIM), circuit_sequence: Vec::new(), max_pulses }
    }


    pub fn basis(&self) -> &'static Matrix {
        angular_momentum_basis(&self.logical_qubits.map(|q| q.coupling))
    }

    pub fn n_pulses(&self) -> usize {
        self.circuit_sequence.len()
    }

    pub fn allowed_pairs(&self) -> [bool; N_PAIRS] {
        let last = self.circuit_sequence.last().map(|g| g.pair());
        std::array::from_fn(|k| last != Some(k))
    }
}
