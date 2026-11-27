// SPDX-License-Identifier: MIT
//! Small classical models built on the autodiff tape, plus synthetic data
//! generators used by the CLI and tests.

use crate::graph::Graph;
use crate::optim::Optimizer;
use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::{Error, Result};

fn random_matrix(rows: usize, cols: usize, scale: f64, rng: &mut Rng) -> Tensor {
    let mut weights = Tensor::zeros(vec![rows, cols]).expect("valid zero matrix");
    for value in weights.data_mut() {
        *value = rng.normal() * scale;
    }
    weights
}

fn check_regression_data(x: &Tensor, y: &Tensor) -> Result<()> {
    if x.rank() != 2 {
        return Err(Error::shape(format!(
            "features must be rank 2, received {:?}",
            x.shape()
        )));
    }
    if y.rank() != 2 || y.shape()[1] != 1 {
        return Err(Error::shape(format!(
            "targets must have shape [samples, 1], received {:?}",
            y.shape()
        )));
    }
    if x.shape()[0] != y.shape()[0] {
        return Err(Error::shape(format!(
            "feature rows {} differ from target rows {}",
            x.shape()[0],
            y.shape()[0]
        )));
    }
    if x.shape()[0] == 0 {
        return Err(Error::input("training data must not be empty"));
    }
    Ok(())
}

/// Ordinary least squares fitted with gradient descent.
#[derive(Clone, Debug)]
pub struct LinearRegression {
    pub w: Tensor,
    pub b: Tensor,
}

impl LinearRegression {
    pub fn new(features: usize, rng: &mut Rng) -> Self {
        Self {
            w: random_matrix(features, 1, 0.1, rng),
            b: Tensor::new(vec![0.0], vec![1]).expect("valid bias"),
        }
    }

    pub fn predict(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() != 2 || x.shape()[1] != self.w.shape()[0] {
            return Err(Error::shape(format!(
                "expected features with {} columns, received {:?}",
                self.w.shape()[0],
                x.shape()
            )));
        }
        let prediction = x.matmul(&self.w)?;
        Ok(prediction.add_scalar(self.b.scalar_value()?))
    }

    /// Fits with the supplied optimizer, returning the mean squared error at
    /// the start of each epoch.
    pub fn fit<O: Optimizer>(
        &mut self,
        x: &Tensor,
        y: &Tensor,
        epochs: usize,
        optimizer: &mut O,
    ) -> Result<Vec<f64>> {
        check_regression_data(x, y)?;
        if x.shape()[1] != self.w.shape()[0] {
            return Err(Error::shape("feature count does not match model"));
        }
        if epochs == 0 {
            return Err(Error::input("epochs must be positive"));
        }
        let mut losses = Vec::with_capacity(epochs);
        for _ in 0..epochs {
            let mut graph = Graph::new();
            let x_id = graph.leaf(x.clone());
            let y_id = graph.leaf(y.clone());
            let w_id = graph.leaf(self.w.clone());
            let b_id = graph.leaf(self.b.clone());
            let prediction = graph.matmul(x_id, w_id)?;
            let prediction = graph.add_scalar_node(prediction, b_id)?;
            let difference = graph.sub(prediction, y_id)?;
            let squared = graph.mul(difference, difference)?;
            let loss = graph.mean_all(squared);
            graph.backward(loss)?;
            losses.push(graph.value(loss).scalar_value()?);

            let mut params = vec![self.w.clone(), self.b.clone()];
            let grads = vec![graph.grad(w_id).clone(), graph.grad(b_id).clone()];
            optimizer.step(&mut params, &grads)?;
            self.w = params.remove(0);
            self.b = params.remove(0);
        }
        Ok(losses)
    }
}

/// Binary logistic regression with a numerically stable BCE-with-logits loss.
#[derive(Clone, Debug)]
pub struct LogisticRegression {
    pub w: Tensor,
    pub b: Tensor,
}

impl LogisticRegression {
    pub fn new(features: usize, rng: &mut Rng) -> Self {
        Self {
            w: random_matrix(features, 1, 0.1, rng),
            b: Tensor::new(vec![0.0], vec![1]).expect("valid bias"),
        }
    }

    pub fn predict_proba(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() != 2 || x.shape()[1] != self.w.shape()[0] {
            return Err(Error::shape(format!(
                "expected features with {} columns, received {:?}",
                self.w.shape()[0],
                x.shape()
            )));
        }
        Ok(x.matmul(&self.w)?
            .add_scalar(self.b.scalar_value()?)
            .sigmoid())
    }

    pub fn predict(&self, x: &Tensor) -> Result<Vec<usize>> {
        Ok(self
            .predict_proba(x)?
            .data()
            .iter()
            .map(|probability| usize::from(*probability >= 0.5))
            .collect())
    }

    pub fn fit<O: Optimizer>(
        &mut self,
        x: &Tensor,
        y: &Tensor,
        epochs: usize,
        optimizer: &mut O,
    ) -> Result<Vec<f64>> {
        check_regression_data(x, y)?;
        if x.shape()[1] != self.w.shape()[0] {
            return Err(Error::shape("feature count does not match model"));
        }
        if y.data().iter().any(|value| *value != 0.0 && *value != 1.0) {
            return Err(Error::input("logistic targets must be 0 or 1"));
        }
        if epochs == 0 {
            return Err(Error::input("epochs must be positive"));
        }
        let mut losses = Vec::with_capacity(epochs);
        for _ in 0..epochs {
            let mut graph = Graph::new();
            let x_id = graph.leaf(x.clone());
            let w_id = graph.leaf(self.w.clone());
            let b_id = graph.leaf(self.b.clone());
            let logits = graph.matmul(x_id, w_id)?;
            let logits = graph.add_scalar_node(logits, b_id)?;
            let loss = graph.bce_with_logits(logits, y)?;
            graph.backward(loss)?;
            losses.push(graph.value(loss).scalar_value()?);

            let mut params = vec![self.w.clone(), self.b.clone()];
            let grads = vec![graph.grad(w_id).clone(), graph.grad(b_id).clone()];
            optimizer.step(&mut params, &grads)?;
            self.w = params.remove(0);
            self.b = params.remove(0);
        }
        Ok(losses)
    }
}

/// Multinomial logistic regression.
#[derive(Clone, Debug)]
pub struct SoftmaxRegression {
    pub w: Tensor,
    pub b: Tensor,
    pub classes: usize,
}

impl SoftmaxRegression {
    pub fn new(features: usize, classes: usize, rng: &mut Rng) -> Result<Self> {
        if classes < 2 {
            return Err(Error::input("softmax regression needs at least two classes"));
        }
        Ok(Self {
            w: random_matrix(features, classes, 0.1, rng),
            b: Tensor::new(vec![0.0; classes], vec![classes]).expect("valid bias"),
            classes,
        })
    }

    pub fn predict_proba(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() != 2 || x.shape()[1] != self.w.shape()[0] {
            return Err(Error::shape(format!(
                "expected features with {} columns, received {:?}",
                self.w.shape()[0],
                x.shape()
            )));
        }
        let logits = x.matmul(&self.w)?.add_bias(&self.b)?;
        softmax_rows(&logits)
    }

    pub fn predict(&self, x: &Tensor) -> Result<Vec<usize>> {
        let probabilities = self.predict_proba(x)?;
        let rows = probabilities.shape()[0];
        let cols = probabilities.shape()[1];
        Ok((0..rows)
            .map(|row| {
                let mut best = 0usize;
                for col in 1..cols {
                    if probabilities.data()[row * cols + col]
                        > probabilities.data()[row * cols + best]
                    {
                        best = col;
                    }
                }
                best
            })
            .collect())
    }

    pub fn fit<O: Optimizer>(
        &mut self,
        x: &Tensor,
        labels: &[usize],
        epochs: usize,
        optimizer: &mut O,
    ) -> Result<Vec<f64>> {
        if x.rank() != 2 {
            return Err(Error::shape("features must be rank 2"));
        }
        if x.shape()[1] != self.w.shape()[0] {
            return Err(Error::shape("feature count does not match model"));
        }
        if labels.len() != x.shape()[0] {
            return Err(Error::shape("label count does not match feature rows"));
        }
        if labels.iter().any(|label| *label >= self.classes) {
            return Err(Error::input("label is out of range"));
        }
        if epochs == 0 {
            return Err(Error::input("epochs must be positive"));
        }
        let mut losses = Vec::with_capacity(epochs);
        for _ in 0..epochs {
            let mut graph = Graph::new();
            let x_id = graph.leaf(x.clone());
            let w_id = graph.leaf(self.w.clone());
            let b_id = graph.leaf(self.b.clone());
            let logits = graph.matmul(x_id, w_id)?;
            let logits = graph.add_bias(logits, b_id)?;
            let loss = graph.cross_entropy(logits, labels)?;
            graph.backward(loss)?;
            losses.push(graph.value(loss).scalar_value()?);

            let mut params = vec![self.w.clone(), self.b.clone()];
            let grads = vec![graph.grad(w_id).clone(), graph.grad(b_id).clone()];
            optimizer.step(&mut params, &grads)?;
            self.w = params.remove(0);
            self.b = params.remove(0);
        }
        Ok(losses)
    }
}

/// Row-wise softmax with max subtraction for numerical stability.
pub fn softmax_rows(logits: &Tensor) -> Result<Tensor> {
    if logits.rank() != 2 {
        return Err(Error::shape("softmax requires rank-2 logits"));
    }
    let rows = logits.shape()[0];
    let cols = logits.shape()[1];
    let mut output = Tensor::zeros(vec![rows, cols])?;
    for row in 0..rows {
        let offset = row * cols;
        let max = logits.data()[offset..offset + cols]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = logits.data()[offset..offset + cols]
            .iter()
            .map(|value| (value - max).exp())
            .sum();
        for col in 0..cols {
            output.data_mut()[offset + col] =
                (logits.data()[offset + col] - max).exp() / sum;
        }
    }
    Ok(output)
}

/// Synthetic linear data: `y = Xw + b + noise`.
pub fn make_linear_data(
    samples: usize,
    features: usize,
    noise: f64,
    rng: &mut Rng,
) -> (Tensor, Tensor, Tensor) {
    let mut x = vec![0.0f64; samples * features];
    for value in &mut x {
        *value = rng.normal();
    }
    let x = Tensor::new(x, vec![samples, features]).expect("valid feature matrix");
    let mut true_w = Tensor::zeros(vec![features, 1]).expect("valid weight shape");
    for value in true_w.data_mut() {
        *value = rng.normal() * 0.5;
    }
    let bias = rng.normal() * 0.2;
    let mut y = vec![0.0f64; samples];
    for row in 0..samples {
        let mut prediction = bias;
        for col in 0..features {
            prediction += x.data()[row * features + col] * true_w.data()[col];
        }
        y[row] = prediction + noise * rng.normal();
    }
    let y = Tensor::new(y, vec![samples, 1]).expect("valid target matrix");
    (x, y, true_w)
}

/// Synthetic binary classification data with a noisy linear boundary.
pub fn make_logistic_data(samples: usize, rng: &mut Rng) -> (Tensor, Tensor) {
    let mut features = vec![0.0f64; samples * 2];
    let mut targets = vec![0.0f64; samples];
    for row in 0..samples {
        let a = rng.normal();
        let b = rng.normal();
        features[row * 2] = a;
        features[row * 2 + 1] = b;
        let logit = 1.5 * a - 1.0 * b + 0.2 + 0.15 * rng.normal();
        targets[row] = usize::from(logit > 0.0) as f64;
    }
    (
        Tensor::new(features, vec![samples, 2]).expect("valid features"),
        Tensor::new(targets, vec![samples, 1]).expect("valid targets"),
    )
}

/// Gaussian blobs with balanced assignments.
pub fn make_blobs(
    points: usize,
    clusters: usize,
    spread: f64,
    rng: &mut Rng,
) -> (Tensor, Vec<usize>, Tensor) {
    let mut centers = Tensor::zeros(vec![clusters, 2]).expect("valid centers");
    for value in centers.data_mut() {
        *value = rng.normal() * 3.0;
    }
    let mut features = vec![0.0f64; points * 2];
    let mut labels = Vec::with_capacity(points);
    for row in 0..points {
        let label = row % clusters;
        labels.push(label);
        for axis in 0..2 {
            features[row * 2 + axis] =
                centers.data()[label * 2 + axis] + spread * rng.normal();
        }
    }
    (
        Tensor::new(features, vec![points, 2]).expect("valid blobs"),
        labels,
        centers,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_rows_sum_to_one() {
        let logits = Tensor::new(vec![1.0, 2.0, 3.0, 0.5, -1.0, 0.0], vec![2, 3]).unwrap();
        let probabilities = softmax_rows(&logits).unwrap();
        for row in 0..2 {
            let sum: f64 = probabilities.data()[row * 3..row * 3 + 3].iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn generated_shapes_are_consistent() {
        let mut rng = Rng::seeded(3);
        let (x, y, w) = make_linear_data(16, 4, 0.1, &mut rng);
        assert_eq!(x.shape(), &[16, 4]);
        assert_eq!(y.shape(), &[16, 1]);
        assert_eq!(w.shape(), &[4, 1]);
    }
}
