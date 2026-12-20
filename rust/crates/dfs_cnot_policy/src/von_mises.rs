use std::{error::Error, f64::consts::PI, fmt};

use burn::prelude::*;
use rand::{
    Rng,
    distributions::{Distribution, Standard},
};
use rand_distr::StandardNormal;

const LN_2PI: f64 = 1.837_877_066_409_345_6;

const BRANCH: f64 = 3.75;
const I0_SMALL: [f64; 7] = [
    0.0045813, 0.0360768, 0.2659732, 1.2067492, 3.0899424, 3.5156229, 1.0,
];
const I0_LARGE: [f64; 9] = [
    0.00392377,
    -0.01647633,
    0.02635537,
    -0.02057706,
    0.00916281,
    -0.00157565,
    0.00225319,
    0.01328592,
    0.39894228,
];

const I1_SMALL: [f64; 7] = [
    0.00032411, 0.00301532, 0.02658733, 0.15084934, 0.51498869, 0.87890594, 0.5,
];
const I0_MINUS_I1_LARGE: [f64; 8] = [
    0.00812436,
    -0.03435287,
    0.05530849,
    -0.04340673,
    0.01947836,
    -0.00321366,
    0.00587337,
    0.05316616,
];
const SPREAD_SERIES_FROM: f64 = 16.0;
const SPREAD_SERIES: [f64; 5] = [0.40625, 0.1953125, 0.125, 0.125, 0.5];

const KAPPA_UNIFORM: f64 = 1e-8;
const KAPPA_TAYLOR: f64 = 1e-5;
const KAPPA_NORMAL: f64 = 1e6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VonMisesError {
    MuNotFinite,
    KappaInvalid,
}

impl fmt::Display for VonMisesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::MuNotFinite => "von Mises mean direction must be finite",
            Self::KappaInvalid => "von Mises concentration must be finite and non-negative",
        })
    }
}

impl Error for VonMisesError {}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VonMises {
    mu: f64,
    kappa: f64,
}

impl VonMises {
    pub fn new(mu: f64, kappa: f64) -> Result<Self, VonMisesError> {
        if !mu.is_finite() {
            return Err(VonMisesError::MuNotFinite);
        }
        if !kappa.is_finite() || kappa < 0.0 {
            return Err(VonMisesError::KappaInvalid);
        }
        Ok(Self { mu, kappa })
    }

    pub fn mu(&self) -> f64 {
        self.mu
    }

    pub fn kappa(&self) -> f64 {
        self.kappa
    }

    pub fn log_prob(&self, theta: f64) -> f64 {
        let s = ((theta - self.mu) / 2.0).sin();
        -2.0 * self.kappa * s * s - LN_2PI - ln_i0e(self.kappa)
    }

    pub fn entropy(&self) -> f64 {
        LN_2PI + ln_i0e(self.kappa) + expected_spread(self.kappa)
    }
}

impl Distribution<f64> for VonMises {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let (mu, kappa) = (self.mu, self.kappa);
        if kappa < KAPPA_UNIFORM {
            return PI * (2.0 * unit(rng) - 1.0);
        }
        if kappa > KAPPA_NORMAL {
            let z: f64 = StandardNormal.sample(rng);
            return wrap(mu + z / kappa.sqrt());
        }
        let s = if kappa < KAPPA_TAYLOR {
            1.0 / kappa + kappa
        } else {
            let r = 1.0 + (1.0 + 4.0 * kappa * kappa).sqrt();
            let rho = (r - (2.0 * r).sqrt()) / (2.0 * kappa);
            (1.0 + rho * rho) / (2.0 * rho)
        };
        let w = loop {
            let z = (PI * unit(rng)).cos();
            let w = (1.0 + s * z) / (s + z);
            let y = kappa * (s - w);
            let v = unit(rng);
            if y * (2.0 - y) - v >= 0.0 || (y / v).ln() + 1.0 - y >= 0.0 {
                break w;
            }
        };
        let offset = w.clamp(-1.0, 1.0).acos();
        wrap(if unit(rng) < 0.5 {
            mu - offset
        } else {
            mu + offset
        })
    }
}

fn unit<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    Standard.sample(rng)
}

fn wrap(theta: f64) -> f64 {
    let m = (theta.abs() + PI) % (2.0 * PI) - PI;
    if theta < 0.0 { -m } else { m }
}

fn ln_i0e(kappa: f64) -> f64 {
    if kappa < BRANCH {
        let t = kappa / BRANCH;
        horner(t * t, &I0_SMALL).ln() - kappa
    } else {
        horner(BRANCH / kappa, &I0_LARGE).ln() - 0.5 * kappa.ln()
    }
}

fn expected_spread(kappa: f64) -> f64 {
    if kappa < BRANCH {
        let t = kappa / BRANCH;
        kappa * (1.0 - kappa * horner(t * t, &I1_SMALL) / horner(t * t, &I0_SMALL))
    } else if kappa < SPREAD_SERIES_FROM {
        let u = BRANCH / kappa;
        BRANCH * horner(u, &I0_MINUS_I1_LARGE) / horner(u, &I0_LARGE)
    } else {
        horner(kappa.recip(), &SPREAD_SERIES)
    }
}

fn horner(x: f64, coeffs: &[f64]) -> f64 {
    coeffs.iter().fold(0.0, |acc, &c| acc * x + c)
}

pub fn log_prob_tensor<const D: usize>(
    theta: Tensor<D>,
    mu: Tensor<D>,
    kappa: Tensor<D>,
) -> Tensor<D> {
    let s = (theta - mu).div_scalar(2.0).sin();
    (s.clone() * s) * kappa.clone().mul_scalar(-2.0) - ln_i0e_tensor(kappa).add_scalar(LN_2PI)
}

fn ln_i0e_tensor<const D: usize>(kappa: Tensor<D>) -> Tensor<D> {
    let small_k = kappa.clone().clamp_max(BRANCH);
    let large_k = kappa.clone().clamp_min(BRANCH);
    let t = small_k.clone().div_scalar(BRANCH);
    let small = horner_tensor(t.clone() * t, &I0_SMALL).log() - small_k;
    let large = horner_tensor(large_k.clone().recip().mul_scalar(BRANCH), &I0_LARGE).log()
        - large_k.log().mul_scalar(0.5);
    small.mask_where(kappa.greater_equal_elem(BRANCH), large)
}

pub fn entropy_tensor<const D: usize>(kappa: Tensor<D>) -> Tensor<D> {
    (ln_i0e_tensor(kappa.clone()) + expected_spread_tensor(kappa)).add_scalar(LN_2PI)
}

fn expected_spread_tensor<const D: usize>(kappa: Tensor<D>) -> Tensor<D> {
    let small_k = kappa.clone().clamp_max(BRANCH);
    let mid_k = kappa.clone().clamp(BRANCH, SPREAD_SERIES_FROM);
    let large_k = kappa.clone().clamp_min(SPREAD_SERIES_FROM);
    let t = small_k.clone().div_scalar(BRANCH);
    let t2 = t.clone() * t;
    let ratio = horner_tensor(t2.clone(), &I1_SMALL) / horner_tensor(t2, &I0_SMALL);
    let small = small_k.clone() - small_k.clone() * small_k * ratio;
    let u = mid_k.recip().mul_scalar(BRANCH);
    let mid = (horner_tensor(u.clone(), &I0_MINUS_I1_LARGE) / horner_tensor(u, &I0_LARGE))
        .mul_scalar(BRANCH);
    let large = horner_tensor(large_k.recip(), &SPREAD_SERIES);
    small
        .mask_where(kappa.clone().greater_equal_elem(BRANCH), mid)
        .mask_where(kappa.greater_equal_elem(SPREAD_SERIES_FROM), large)
}

fn horner_tensor<const D: usize>(x: Tensor<D>, coeffs: &[f64]) -> Tensor<D> {
    coeffs
        .iter()
        .fold(x.zeros_like(), |acc, &c| (acc * x.clone()).add_scalar(c))
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    const LN_I0E: [(f64, f64); 12] = [
        (0.0, 0.0),
        (1e-8, -9.999999975e-9),
        (1e-3, -0.000999750000015625),
        (0.5, -0.4384502808145187),
        (1.0, -0.7640856414928213),
        (3.7499, -1.5396311048509814),
        (3.75, -1.5396457880279808),
        (10.0, -2.0570279168813044),
        (100.0, -3.2202673100574164),
        (1e3, -4.3726911101305355),
        (1e5, -6.675400015683537),
        (1e7, -8.977986346183831),
    ];
    const LOG_PROB: [(f64, f64, f64, f64); 6] = [
        (0.3, -2.0, 0.0, -1.8378770664093456),
        (1.0, 0.5, 2.5, -0.8347593328794417),
        (-3.0, 3.0, 7.0, -0.24417797493963211),
        (1.001, 1.0, 1e5, 4.787522953440858),
        (2.0, -1.0, 1e3, -1987.4576825567242),
        (0.0, 1.0, 1e-6, -1.8378765261072896),
    ];
    const MEAN_COS: [(f64, f64); 11] = [
        (1e-7, 4.999999999999994e-8),
        (1e-6, 4.999999999999375e-7),
        (1e-3, 0.0004999999375000105),
        (0.5, 0.24249961258080194),
        (1.0, 0.4463899658965345),
        (3.75, 0.8531704594530685),
        (4.0, 0.8635226110245506),
        (100.0, 0.9949873730051688),
        (1e4, 0.999949998749875),
        (1e6, 0.999999499999875),
        (1e7, 0.9999999499999987),
    ];

    const ENTROPY: [(f64, f64); 14] = [
        (0.0, 1.8378770664093456),
        (1e-6, 1.8378770664090955),
        (0.05, 1.837252359242523),
        (0.5, 1.7781769793044258),
        (1.0, 1.6274014590199897),
        (3.7499, 0.8488587762380717),
        (3.75, 0.848842055432358),
        (10.0, 0.2948508899795815),
        (15.9999, 0.049077643187285816),
        (16.0, 0.04907440993055821),
        (50.0, -0.5319958006437376),
        (1e3, -2.03468891852547),
        (1e5, -4.337521699261691),
        (1e6, -5.488816495777277),
    ];
    const ENTROPY_SLOPE: [(f64, f64); 8] = [
        (1e-6, -4.999999999998125e-7),
        (0.05, -0.024976578766256044),
        (1.0, -0.35434603245035623),
        (3.75, -0.1672051672343318),
        (10.0, -0.05298387602951359),
        (16.0, -0.032332462468597285),
        (1e3, -0.0005002503757832876),
        (1e6, -5.00000250000375e-7),
    ];

    fn mean_cos(kappa: f64) -> f64 {
        MEAN_COS
            .iter()
            .find(|&&(k, _)| k == kappa)
            .expect("kappa missing from MEAN_COS")
            .1
    }

    #[test]
    fn new_validates_parameters() {
        assert_eq!(
            VonMises::new(f64::NAN, 1.0),
            Err(VonMisesError::MuNotFinite)
        );
        assert_eq!(
            VonMises::new(f64::NEG_INFINITY, 1.0),
            Err(VonMisesError::MuNotFinite)
        );
        for kappa in [f64::NAN, f64::INFINITY, -1e-300, -1.0] {
            assert_eq!(VonMises::new(0.0, kappa), Err(VonMisesError::KappaInvalid));
        }
        let d = VonMises::new(-7.5, 0.0).unwrap();
        assert_eq!((d.mu(), d.kappa()), (-7.5, 0.0));
    }

    #[test]
    fn ln_i0e_values() {
        for (kappa, want) in LN_I0E {
            let got = ln_i0e(kappa);
            assert!((got - want).abs() < 5e-7, "kappa = {kappa}: {got} vs {want}");
        }
    }

    #[test]
    fn ln_i0e_continuous() {
        assert!((ln_i0e(BRANCH) - ln_i0e(BRANCH - 1e-12)).abs() < 1e-7);
    }

    #[test]
    fn log_prob_values() {
        for (theta, mu, kappa, want) in LOG_PROB {
            let got = VonMises::new(mu, kappa).unwrap().log_prob(theta);
            assert!(
                (got - want).abs() < 5e-7 + 1e-12 * want.abs(),
                "{theta}, {mu}, {kappa}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn log_prob_periodic() {
        let d = VonMises::new(0.7, 12.0).unwrap();
        let turned = VonMises::new(0.7 - 6.0 * PI, 12.0).unwrap();
        for theta in [-3.0, -0.5, 0.0, 1.2, 3.1] {
            assert!((d.log_prob(theta) - d.log_prob(theta + 2.0 * PI)).abs() < 1e-9);
            assert!((d.log_prob(theta) - turned.log_prob(theta)).abs() < 1e-9);
        }
    }

    #[test]
    fn density_normalized() {
        let n = 200_000;
        let h = 2.0 * PI / n as f64;
        for kappa in [0.0, 0.5, 4.0, 50.0, 1e3, 1e5] {
            let d = VonMises::new(0.3, kappa).unwrap();
            let total = (0..n)
                .map(|i| d.log_prob(-PI + i as f64 * h).exp())
                .sum::<f64>()
                * h;
            assert!((total - 1.0).abs() < 1e-6, "kappa = {kappa}: integral = {total}");
        }
    }

    #[test]
    fn wrap_range() {
        for theta in [-1e6, -10.0, -PI, -1.0, 0.0, 2.0, PI, 10.0, 1e6] {
            let w = wrap(theta);
            assert!((-PI..=PI).contains(&w), "wrap({theta}) = {w}");
            let turns = (theta - w) / (2.0 * PI);
            assert!((turns - turns.round()).abs() < 1e-9, "wrap({theta}) = {w}");
        }
    }

    #[test]
    fn sample_range() {
        let mut rng = StdRng::seed_from_u64(1);
        for kappa in [1e-9, 1e-6, 2.0, 1e7] {
            for mu in [-1e3, -PI, 0.0, 3.0, 10.0, 1e3] {
                let d = VonMises::new(mu, kappa).unwrap();
                for _ in 0..2_000 {
                    let theta = d.sample(&mut rng);
                    assert!(
                        (-PI..=PI).contains(&theta),
                        "kappa = {kappa}, mu = {mu}: theta = {theta}"
                    );
                }
            }
        }
    }

    #[test]
    fn sample_moments() {
        let mut rng = StdRng::seed_from_u64(2);
        let n = 200_000;
        for kappa in [1e-6, 0.5, 4.0, 100.0, 1e7] {
            let d = VonMises::new(1.0, kappa).unwrap();
            let (cos, sin): (Vec<f64>, Vec<f64>) = (0..n)
                .map(|_| {
                    let delta = d.sample(&mut rng) - 1.0;
                    (delta.cos(), delta.sin())
                })
                .unzip();
            for (values, want, what) in [(cos, mean_cos(kappa), "cos"), (sin, 0.0, "sin")] {
                let mean = values.iter().sum::<f64>() / n as f64;
                let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
                let tol = 5.0 * (var / n as f64).sqrt() + 1e-12;
                assert!(
                    (mean - want).abs() < tol,
                    "kappa = {kappa}: E[{what}] = {mean}, want {want} +/- {tol}"
                );
            }
        }
    }

    #[test]
    fn sample_ks_test() {
        let mut rng = StdRng::seed_from_u64(3);
        let n = 100_000;
        for kappa in [0.5, 4.0] {
            let mu = 2.5;
            let d = VonMises::new(mu, kappa).unwrap();
            let mut deltas: Vec<f64> = (0..n).map(|_| wrap(d.sample(&mut rng) - mu)).collect();
            deltas.sort_by(f64::total_cmp);

            let centred = VonMises::new(0.0, kappa).unwrap();
            let grid = 100_000;
            let h = 2.0 * PI / grid as f64;
            let mut cdf = vec![0.0; grid + 1];
            for i in 0..grid {
                let (a, b) = (-PI + i as f64 * h, -PI + (i + 1) as f64 * h);
                cdf[i + 1] =
                    cdf[i] + 0.5 * h * (centred.log_prob(a).exp() + centred.log_prob(b).exp());
            }

            let distance = deltas.iter().enumerate().fold(0.0_f64, |worst, (i, &x)| {
                let pos = (x + PI) / h;
                let j = (pos as usize).min(grid - 1);
                let f = cdf[j] + (cdf[j + 1] - cdf[j]) * (pos - j as f64);
                let below = (f - i as f64 / n as f64).abs();
                let above = ((i + 1) as f64 / n as f64 - f).abs();
                worst.max(below).max(above)
            });
            let critical = 1.95 / (n as f64).sqrt();
            assert!(
                distance < critical,
                "kappa = {kappa}: KS distance {distance} >= {critical}"
            );
        }
    }

    #[test]
    fn tensor_log_prob() {
        let device = Device::default();
        let mut cases = Vec::new();
        for kappa in [0.0, 1e-6, 0.3, 3.7499, 3.75, 20.0, 1e3, 1e5, 1e6] {
            let one_sigma = if kappa > 0.0 {
                1.0 / f64::sqrt(kappa)
            } else {
                1.0
            };
            for delta in [0.0, 1e-3, one_sigma, 1.0, 3.0, -2.5] {
                let (theta, mu, k) = ((0.4 + delta) as f32, 0.4_f32, kappa as f32);
                cases.push((theta, mu, k));
            }
        }
        let column = |f: fn(&(f32, f32, f32)) -> f32| {
            Tensor::<1>::from_floats(cases.iter().map(f).collect::<Vec<_>>().as_slice(), &device)
        };
        let got: Vec<f32> = log_prob_tensor(column(|c| c.0), column(|c| c.1), column(|c| c.2))
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (&(theta, mu, kappa), got) in cases.iter().zip(got) {
            let want = VonMises::new(mu.into(), kappa.into())
                .unwrap()
                .log_prob(theta.into());
            let tol = 2e-6 + 2e-7 * want.abs();
            assert!(
                (f64::from(got) - want).abs() < tol,
                "theta = {theta}, mu = {mu}, kappa = {kappa}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn tensor_log_prob_grad() {
        let device = Device::default().autodiff();
        for kappa in [1e-7, 1e-3, 1.0, 3.75, 1e4, 1e6] {
            let delta = if kappa > 1.0 {
                1.0 / f64::sqrt(kappa)
            } else {
                0.5
            };
            let theta = (1.0 + delta) as f32;
            let theta_t = Tensor::<1>::from_floats([theta], &device);
            let mu_t = Tensor::<1>::from_floats([1.0_f32], &device).require_grad();
            let kappa_t = Tensor::<1>::from_floats([kappa as f32], &device).require_grad();
            let grads = log_prob_tensor(theta_t, mu_t.clone(), kappa_t.clone())
                .sum()
                .backward();
            let d_kappa = f64::from(kappa_t.grad(&grads).unwrap().into_scalar::<f32>());
            let d_mu = f64::from(mu_t.grad(&grads).unwrap().into_scalar::<f32>());

            let delta = f64::from(theta) - 1.0;
            let (want_kappa, want_mu) = (delta.cos() - mean_cos(kappa), kappa * delta.sin());
            assert!(
                d_kappa.is_finite() && d_mu.is_finite(),
                "kappa = {kappa}: NaN/inf gradient"
            );
            assert!(
                (d_kappa - want_kappa).abs() < 1e-5,
                "kappa = {kappa}: d/dkappa {d_kappa} vs {want_kappa}"
            );
            assert!(
                kappa * (d_kappa - want_kappa).abs() < 1e-3,
                "kappa = {kappa}: kappa*d/dkappa is off"
            );
            assert!(
                (d_mu - want_mu).abs() < 1e-5 + 1e-4 * want_mu.abs(),
                "kappa = {kappa}: d/dmu {d_mu} vs {want_mu}"
            );
        }
    }

    #[test]
    fn entropy_values() {
        for (kappa, want) in ENTROPY {
            let got = VonMises::new(0.3, kappa).unwrap().entropy();
            assert!((got - want).abs() < 1.5e-6, "kappa = {kappa}: {got} vs {want}");
        }
    }

    #[test]
    fn entropy_integral() {
        let n = 200_000;
        let h = 2.0 * PI / n as f64;
        for kappa in [0.0, 0.5, 4.0, 12.0, 50.0, 1e3, 1e5] {
            let d = VonMises::new(-1.1, kappa).unwrap();
            let integral = -(0..n)
                .map(|i| {
                    let ln_f = d.log_prob(-PI + i as f64 * h);
                    ln_f.exp() * ln_f
                })
                .sum::<f64>()
                * h;
            let got = d.entropy();
            assert!((got - integral).abs() < 2e-6, "kappa = {kappa}: {got} vs integral = {integral}");
        }
    }

    #[test]
    fn entropy_monotone() {
        let h = |kappa: f64| VonMises::new(0.0, kappa).unwrap().entropy();
        let grid: Vec<f64> = (0..=1100).map(|i| 10f64.powf(-4.0 + i as f64 / 100.0)).collect();
        for w in grid.windows(2) {
            assert!(h(w[1]) < h(w[0]), "H({}) = {} >= H({}) = {}", w[1], h(w[1]), w[0], h(w[0]));
        }
        for at in [BRANCH, SPREAD_SERIES_FROM] {
            assert!((h(at) - h(at - 1e-12)).abs() < 2e-6, "jump at kappa = {at}");
        }
    }

    #[test]
    fn tensor_entropy() {
        let device = Device::default();
        let kappas: Vec<f32> = ENTROPY.iter().map(|&(k, _)| k as f32).collect();
        let got: Vec<f32> = entropy_tensor(Tensor::<1>::from_floats(kappas.as_slice(), &device))
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (&kappa, got) in kappas.iter().zip(got) {
            let want = VonMises::new(0.0, kappa.into()).unwrap().entropy();
            assert!(
                (f64::from(got) - want).abs() < 2e-6 + 2e-7 * want.abs(),
                "kappa = {kappa}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn tensor_entropy_grad() {
        let device = Device::default().autodiff();
        for (kappa, want) in ENTROPY_SLOPE {
            let kappa_t = Tensor::<1>::from_floats([kappa as f32], &device).require_grad();
            let grads = entropy_tensor(kappa_t.clone()).sum().backward();
            let got = f64::from(kappa_t.grad(&grads).unwrap().into_scalar::<f32>());
            assert!(got.is_finite(), "kappa = {kappa}: NaN/inf gradient");
            assert!(
                kappa * (got - want).abs() < 1e-4,
                "kappa = {kappa}: dH/dkappa {got} vs {want}"
            );
            assert!(
                (got - want).abs() < 1e-5 + 1e-3 * want.abs(),
                "kappa = {kappa}: dH/dkappa {got} vs {want}"
            );
        }
    }
}
