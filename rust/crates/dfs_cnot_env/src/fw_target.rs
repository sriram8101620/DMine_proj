use std::f64::consts::PI;

use crate::{Matrix, DIM};
use crate::action::{wrap_power, Gate};
use crate::reward::{cnot, Target};

pub fn fw_cnot_gates() -> Vec<Gate> {
    let p1 = (-1.0 / 3.0_f64.sqrt()).acos() / PI;
    let p2 = (1.0 / 3.0_f64).asin() / PI;
    [
        (3, 1.0 + p1), (4, p2), (2, 0.5), (3, 1.0), (2, -0.5), (4, -0.5), (1, 1.0), (3, -0.5),
        (2, -0.5), (4, 1.0), (1, -0.5), (3, 0.5), (2, -0.5), (4, 1.0), (1, 1.0), (3, -0.5),
        (2, -0.5), (4, -0.5), (3, 1.0), (2, 0.5), (4, 1.0 - p2), (3, 1.0 - p1),
    ]
    .into_iter()
    .map(|(pair, p)| Gate::new(pair, p))
    .collect()
}

impl Target {
    pub fn fong_wandzura() -> Self {
        let physical = fw_cnot_gates().iter().fold(Matrix::identity(DIM, DIM), |u, g| &g.unitary() * &u);
        Self::new(physical, cnot())
    }
}
