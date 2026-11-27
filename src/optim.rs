// SPDX-License-Identifier: MIT
//! Minimal optimizers used by the models: SGD with momentum and Adam.
//!
//! Optimizer state is kept outside the autodiff graph. Each training step
//! rebuilds the graph, differentiates, and then applies one update.

use crate::tensor::Tensor;
use crate::{Error, Result};

/// Common interface for parameter updates.
pub trait Optimizer {
    /// Applies one update to `params` using the matching gradients.
    fn step(&mut self, params: &mut [Tensor], grads: &[Tensor]) -> Result<()>;
}

/// SGD with optional heavy-ball momentum.
#[derive(Clone, Debug)]
pub struct Sgd {
    pub lr: f64,
    pub momentum: f64,
    velocity: Vec<Tensor>,
}

impl Sgd {
    pub fn new(lr: f64, momentum: f64) -> Result<Self> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(Error::input("learning rate must be positive and finite"));
        }
        if !momentum.is_finite() || !(0.0..1.0).contains(&momentum) {
            return Err(Error::input("momentum must be in [0, 1)"));
        }
        Ok(Self {
            lr,
            momentum,
            velocity: Vec::new(),
        })
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, params: &mut [Tensor], grads: &[Tensor]) -> Result<()> {
        if params.len() != grads.len() {
            return Err(Error::input("parameter and gradient counts differ"));
        }
        if self.velocity.len() != params.len() {
            self.velocity = params
                .iter()
                .map(|param| Tensor::zeros(param.shape().to_vec()))
                .collect::<Result<Vec<_>>>()?;
        }
        for (index, (param, grad)) in params.iter_mut().zip(grads.iter()).enumerate() {
            if param.shape() != grad.shape() {
                return Err(Error::shape(format!(
                    "parameter shape {:?} differs from gradient shape {:?}",
                    param.shape(),
                    grad.shape()
                )));
            }
            let velocity = self.velocity[index]
                .mul_scalar(self.momentum)?
                .add(grad)?;
            self.velocity[index] = velocity.clone();
            *param = param.sub(&velocity.mul_scalar(self.lr))?;
        }
        Ok(())
    }
}

/// Adam with bias correction.
#[derive(Clone, Debug)]
pub struct Adam {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    t: u64,
    first_moment: Vec<Tensor>,
    second_moment: Vec<Tensor>,
}

impl Adam {
    pub fn new(lr: f64) -> Result<Self> {
        Self::with_betas(lr, 0.9, 0.999, 1e-8)
    }

    pub fn with_betas(lr: f64, beta1: f64, beta2: f64, eps: f64) -> Result<Self> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(Error::input("learning rate must be positive and finite"));
        }
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err(Error::input("Adam betas must be in [0, 1)"));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Error::input("Adam epsilon must be positive and finite"));
        }
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            t: 0,
            first_moment: Vec::new(),
            second_moment: Vec::new(),
        })
    }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [Tensor], grads: &[Tensor]) -> Result<()> {
        if params.len() != grads.len() {
            return Err(Error::input("parameter and gradient counts differ"));
        }
        if self.first_moment.len() != params.len() {
            self.first_moment = params
                .iter()
                .map(|param| Tensor::zeros(param.shape().to_vec()))
                .collect::<Result<Vec<_>>>()?;
            self.second_moment = params
                .iter()
                .map(|param| Tensor::zeros(param.shape().to_vec()))
                .collect::<Result<Vec<_>>>()?;
        }
        self.t = self.t.saturating_add(1);
        let bias_correction1 = 1.0 - self.beta1.powi(self.t as i32);
        let bias_correction2 = 1.0 - self.beta2.powi(self.t as i32);

        for (index, (param, grad)) in params.iter_mut().zip(grads.iter()).enumerate() {
            if param.shape() != grad.shape() {
                return Err(Error::shape(format!(
                    "parameter shape {:?} differs from gradient shape {:?}",
                    param.shape(),
                    grad.shape()
                )));
            }
            let first = &mut self.first_moment[index];
            let second = &mut self.second_moment[index];
            for element in 0..param.numel() {
                let gradient = grad.data()[element];

                let new_first =
                    self.beta1 * first.data()[element] + (1.0 - self.beta1) * gradient;
                let new_second = self.beta2 * second.data()[element]
                    + (1.0 - self.beta2) * gradient * gradient;
                first.data_mut()[element] = new_first;
                second.data_mut()[element] = new_second;

                let corrected_first = new_first / bias_correction1;
                let corrected_second = new_second / bias_correction2;
                param.data_mut()[element] -= self.lr * corrected_first
                    / (corrected_second.sqrt() + self.eps);
            }
        }
        Ok(())
    }
}

/// L2 norm of every gradient, useful for clipping and diagnostics.
pub fn global_grad_norm(grads: &[Tensor]) -> f64 {
    grads
        .iter()
        .flat_map(|grad| grad.data().iter())
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgd_applies_gradient_descent() {
        let mut optimizer = Sgd::new(0.1, 0.0).unwrap();
        let mut params = vec![Tensor::scalar(2.0)];
        let grads = vec![Tensor::scalar(4.0)];
        optimizer.step(&mut params, &grads).unwrap();
        assert!((params[0].scalar_value().unwrap() - 1.6).abs() < 1e-12);
    }

    #[test]
    fn momentum_accumulates_velocity() {
        let mut optimizer = Sgd::new(1.0, 0.5).unwrap();
        let mut params = vec![Tensor::scalar(0.0)];
        let grads = vec![Tensor::scalar(2.0)];
        optimizer.step(&mut params, &grads).unwrap();
        assert_eq!(params[0].scalar_value().unwrap(), 2.0);
        optimizer.step(&mut params, &grads).unwrap();
        assert_eq!(params[0].scalar_value().unwrap(), 5.0);
    }

    #[test]
    fn adam_first_step_matches_hand_calculation() {
        let mut optimizer = Adam::new(0.1).unwrap();
        let mut params = vec![Tensor::scalar(1.0)];
        let grads = vec![Tensor::scalar(2.0)];
        optimizer.step(&mut params, &grads).unwrap();
        // m_hat = 2, v_hat = 4, update = 0.1 * 2 / (2 + 1e-8)
        assert!((params[0].scalar_value().unwrap() - (1.0 - 0.1)).abs() < 1e-6);
    }

    #[test]
    fn rejects_invalid_hyperparameters() {
        assert!(Sgd::new(0.0, 0.9).is_err());
        assert!(Sgd::new(0.1, 1.0).is_err());
        assert!(Adam::new(-1.0).is_err());
    }
}
