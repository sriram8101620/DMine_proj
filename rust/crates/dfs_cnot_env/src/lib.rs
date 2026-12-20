pub mod operation;

pub mod state;
pub mod action;
pub mod transition;
pub mod reward;
pub mod fw_target;
pub mod observation;
pub mod env;

pub type C64 = faer::c64;

pub type Matrix = faer::Mat<C64>;

pub const ZERO_ZERO: C64 = C64::new(0.0, 0.0);
pub const ONE_ZERO: C64 = C64::new(1.0, 0.0);
pub const ZERO_ONE: C64 = C64::new(0.0, 1.0);

pub const N_QUBITS: usize = 6;
pub const DIM: usize = 1 << N_QUBITS;
pub const N_PAIRS: usize = N_QUBITS - 1;
