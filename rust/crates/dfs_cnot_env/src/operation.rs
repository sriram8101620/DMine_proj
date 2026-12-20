use std::f64::consts::PI;
use std::sync::LazyLock;

use faer::{mat, Mat, Col, Scale, Side};

use crate::{ZERO_ZERO, ONE_ZERO, ZERO_ONE, Matrix, C64};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pauli {
    I,
    X,
    Y,
    Z,
}

impl Pauli {
    pub fn matrix(self) -> Matrix {
        match self {
            Pauli::I => mat![[ONE_ZERO, ZERO_ZERO], [ZERO_ZERO, ONE_ZERO]],
            Pauli::X => mat![[ZERO_ZERO, ONE_ZERO], [ONE_ZERO, ZERO_ZERO]],
            Pauli::Y => mat![[ZERO_ZERO, -ZERO_ONE], [ZERO_ONE, ZERO_ZERO]],
            Pauli::Z => mat![[ONE_ZERO, ZERO_ZERO], [ZERO_ZERO, -ONE_ZERO]],
        }
    }
}

pub fn embed_two_qubit_unitary(h: &Matrix, p: f64, i: usize, j:usize, n:usize) -> Matrix {

    assert!(h.nrows() == 4 && h.ncols() == 4, "h must be 4x4 got {}x{}", h.nrows(), h.ncols());
    assert!(i<n && j<n && i !=j, "indices must be distinct and within {n}, got {i}, {j}" );

    let evd = h.self_adjoint_eigen(Side::Lower).expect("eigendecomposition of h failed");
    let v = evd.U();
    let d = evd.S().column_vector();
    let v_phased = Mat::from_fn(4, 4, |r, c| v[(r, c)] * C64::from_polar(1.0, -PI * p * d[c].re));
    let u4: Matrix = v_phased * v.adjoint();
    embed_two_qubit_operator(&u4, i, j, n)
}

pub fn embed_two_qubit_operator(op: &Matrix, i: usize, j: usize, n: usize) -> Matrix {

    assert!(op.nrows() == 4 && op.ncols() == 4, "op must be 4x4 got {}x{}", op.nrows(), op.ncols());
    assert!(i<n && j<n && i !=j, "indices must be distinct and within {n}, got {i}, {j}" );

    let bi = n - 1 - i;
    let bj = n - 1 - j;
    let spectators = !((1 << bi) | (1 << bj));
    let pair_index = |k: usize| (((k >> bi) & 1) << 1) | ((k >> bj) & 1);

    Mat::from_fn(1 << n, 1 << n, |r, c| {
        if r & spectators == c & spectators {
            op[(pair_index(r), pair_index(c))]
        } else {
            ZERO_ZERO
        }
    })

}

pub fn heisenberg_exchange() -> Matrix {
    let xx = Pauli::X.matrix().kron(Pauli::X.matrix());
    let yy = Pauli::Y.matrix().kron(Pauli::Y.matrix());
    let zz = Pauli::Z.matrix().kron(Pauli::Z.matrix());
    Scale(C64::new(0.25, 0.0)) * (xx + yy + zz)
}

pub fn spin_squared(qubits: &[usize], n: usize) -> Matrix {
    let dim = 1 << n;
    let exchange = heisenberg_exchange();
    let mut s2 = Scale(C64::new(0.75 * qubits.len() as f64, 0.0)) * Matrix::identity(dim, dim);
    for (a, &i) in qubits.iter().enumerate() {
        for &j in &qubits[a + 1..] {
            s2 += Scale(C64::new(2.0, 0.0)) * embed_two_qubit_operator(&exchange, i, j, n);
        }
    }
    s2
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coupling {
    S12,
    S23,
}

impl Coupling {
    fn order(self) -> [usize; 3] {
        match self {
            Coupling::S12 => [0, 1, 2],
            Coupling::S23 => [2, 1, 0],
        }
    }
}

pub fn angular_momentum_basis(couplings: &[Coupling]) -> &'static Matrix {
    let index = match couplings {
        [a] => *a as usize,
        [a, b] => 2 + 2 * (*a as usize) + *b as usize,
        _ => panic!("expected 1 or 2 couplings (8x8 or 64x64), got {}", couplings.len()),
    };
    &ANGULAR_MOMENTUM_BASES[index]
}

static ANGULAR_MOMENTUM_BASES: LazyLock<Vec<Matrix>> = LazyLock::new(|| {
    use Coupling::{S12, S23};
    vec![
        one_block_basis(S12),
        one_block_basis(S23),
        two_block_basis(S12, S12),
        two_block_basis(S12, S23),
        two_block_basis(S23, S12),
        two_block_basis(S23, S23),
    ]
});

const BLOCK_LABELS: [(usize, usize); 3] = [(0, 1), (2, 1), (2, 3)];

fn one_block_basis(c: Coupling) -> Matrix {
    let order = c.order();
    let ops = [
        (spin_squared(&order[..2], 3), &[0, 2][..]),
        (spin_squared(&order, 3), &[1, 3][..]),
    ];
    let labels: Vec<Vec<usize>> = BLOCK_LABELS.iter().map(|&(pair, block)| vec![pair, block]).collect();
    basis_from_labels(3, &order, &ops, &labels)
}

fn two_block_basis(ca: Coupling, cb: Coupling) -> Matrix {
    let a = ca.order();
    let b = cb.order().map(|q| q + 3);
    let order = [a, b].concat();
    let ops = [
        (spin_squared(&a[..2], 6), &[0, 2][..]),
        (spin_squared(&b[..2], 6), &[0, 2][..]),
        (spin_squared(&a, 6), &[1, 3][..]),
        (spin_squared(&b, 6), &[1, 3][..]),
        (spin_squared(&order, 6), &[0, 2, 4, 6][..]),
    ];

    let mut labels = Vec::new();
    for s in [0, 2, 4, 6] {
        let mut level: Vec<_> = BLOCK_LABELS
            .iter()
            .flat_map(|&la| BLOCK_LABELS.iter().map(move |&lb| (la, lb)))
            .filter(|&((_, sa), (_, sb))| (sa.abs_diff(sb)..=sa + sb).contains(&s))
            .collect();
        level.sort_by_key(|&((pa, sa), (pb, sb))| (sa != 1 || sb != 1, pa, pb, sa, sb));
        labels.extend(level.into_iter().map(|((pa, sa), (pb, sb))| vec![pa, pb, sa, sb, s]));
    }
    basis_from_labels(6, &order, &ops, &labels)
}

fn basis_from_labels(n: usize, order: &[usize], ops: &[(Matrix, &[usize])], labels: &[Vec<usize>]) -> Matrix {
    let dim = 1 << n;
    let mut v = Matrix::zeros(dim, dim);
    let mut col = 0;
    for spins in labels {
        let s_tot = spins[spins.len() - 1];
        for n_down in (n - s_tot) / 2..=(n + s_tot) / 2 {
            v.col_mut(col).copy_from(basis_vector(n, order, ops, spins, n_down));
            col += 1;
        }
    }
    assert!(col == dim, "labels give {col} basis vectors, expected {dim}");
    v
}

fn basis_vector(n: usize, order: &[usize], ops: &[(Matrix, &[usize])], spins: &[usize], n_down: usize) -> Col<C64> {
    let dim = 1 << n;
    for t in 0..dim {
        let r = order.iter().enumerate().fold(0usize, |r, (k, &q)| r | (((t >> (n - 1 - k)) & 1) << (n - 1 - q)));
        if r.count_ones() as usize != n_down {
            continue;
        }
        let mut v = Col::zeros(dim);
        v[r] = ONE_ZERO;
        for ((op, spectrum), &s) in ops.iter().zip(spins) {
            v = project(op, s, spectrum, v);
        }
        let norm = v.norm_l2();
        if norm > 1e-6 {
            return Scale(C64::new(1.0 / norm, 0.0)) * v;
        }
    }
    panic!("no state with spins {spins:?} and {n_down} spins down");
}

fn project(op: &Matrix, s: usize, spectrum: &[usize], mut v: Col<C64>) -> Col<C64> {
    let s2 = |t: usize| (t * (t + 2)) as f64 / 4.0;
    for &t in spectrum.iter().filter(|&&t| t != s) {
        let w = op * &v - Scale(C64::new(s2(t), 0.0)) * &v;
        v = Scale(C64::new(1.0 / (s2(s) - s2(t)), 0.0)) * w;
    }
    v
}
