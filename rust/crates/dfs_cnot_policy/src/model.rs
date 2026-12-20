use burn::{
    prelude::*,
    nn::{
        Linear, 
        LinearConfig
    },
    tensor::activation::{
        sigmoid, 
        tanh
    },
};

const LOG_KAPPA_MIN: f32 = -3.0;
const LOG_KAPPA_MAX: f32 = 13.8;

#[derive(Module, Debug)]
pub struct ActorCritic {
    hidden1: Linear,
    hidden2: Linear,
    discrete_head: Linear,
    cont_mu_head: Linear,
    cont_kappa_head: Linear,
    value_head: Linear,
}

#[derive(Debug)]
pub struct PolicyOutput {
    pub discrete_logits: Tensor<2>,
    pub cont_mu: Tensor<2>,
    pub cont_log_kappa: Tensor<2>,
    pub values: Tensor<1>,
}

impl ActorCritic {
    pub fn new(obs_dim: usize, n_discrete: usize, hidden: usize, device: &Device) -> Self {
        Self {
            hidden1: LinearConfig::new(obs_dim, hidden).init(device),
            hidden2: LinearConfig::new(hidden, hidden).init(device),
            discrete_head: LinearConfig::new(hidden, n_discrete).init(device),
            cont_mu_head: LinearConfig::new(hidden, n_discrete).init(device),
            cont_kappa_head: LinearConfig::new(hidden, n_discrete).init(device),
            value_head: LinearConfig::new(hidden, 1).init(device),
        }
    }

    pub fn forward(&self, obs: Tensor<2>) -> PolicyOutput {

        let x = tanh(self.hidden1.forward(obs));
        let x = tanh(self.hidden2.forward(x));

        PolicyOutput {
            discrete_logits: self.discrete_head.forward(x.clone()),
            cont_mu: self.cont_mu_head.forward(x.clone()),
            cont_log_kappa: bounded_log_kappa(self.cont_kappa_head.forward(x.clone())),
            values: self.value_head.forward(x).squeeze_dim(1),
        }
    }
}

fn bounded_log_kappa(raw: Tensor<2>) -> Tensor<2> {
    let start = -LOG_KAPPA_MIN / (LOG_KAPPA_MAX - LOG_KAPPA_MIN);
    sigmoid(raw.add_scalar((start / (1.0 - start)).ln()))
        .mul_scalar(LOG_KAPPA_MAX - LOG_KAPPA_MIN)
        .add_scalar(LOG_KAPPA_MIN)
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;

    use super::*;

    #[test]
    fn log_kappa_bounds() {
        let device = Device::default();
        let raw = Tensor::<2>::from_floats([[0.0_f32, -1e4, 1e4]], &device);
        let v: Vec<f32> = bounded_log_kappa(raw).into_data().try_into_vec().unwrap();
        assert!(v[0].abs() < 1e-5, "{v:?}");
        assert!(v[1] >= LOG_KAPPA_MIN && v[2] <= LOG_KAPPA_MAX, "{v:?}");
    }

    #[test]
    fn forward_shapes() {
        let device = Device::default();
        let model = ActorCritic::new(504, 5, 64, &device);
        let out = model.forward(Tensor::random([8, 504], Distribution::Default, &device));
        assert_eq!(out.discrete_logits.dims(), [8, 5]);
        assert_eq!(out.cont_mu.dims(), [8, 5]);
        assert_eq!(out.values.dims(), [8]);
        let log_kappa: Vec<f32> = out.cont_log_kappa.into_data().try_into_vec().unwrap();
        assert_eq!(log_kappa.len(), 8 * 5);
        assert!(
            log_kappa
                .iter()
                .all(|v| (LOG_KAPPA_MIN..=LOG_KAPPA_MAX).contains(v))
        );
    }

    #[test]
    fn head_gradients() {
        let device = Device::default().autodiff();
        let model = ActorCritic::new(504, 5, 64, &device);
        let out = model.forward(Tensor::random([8, 504], Distribution::Default, &device));
        let loss = out.discrete_logits.sum() + out.cont_mu.sum() + out.cont_log_kappa.sum() + out.values.sum();
        let grads = loss.backward();
        for (name, head) in [
            ("discrete", &model.discrete_head),
            ("mu", &model.cont_mu_head),
            ("kappa", &model.cont_kappa_head),
            ("value", &model.value_head),
        ] {
            let g: Vec<f32> = head
                .weight
                .val()
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec()
                .unwrap();
            assert!(
                g.iter().all(|v| v.is_finite()) && g.iter().any(|&v| v != 0.0),
                "{name}"
            );
        }
    }
}