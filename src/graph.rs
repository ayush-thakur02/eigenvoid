// SPDX-License-Identifier: MIT
//! A reverse-mode automatic differentiation tape.
//!
//! Every operation appends a node whose inputs are earlier nodes. Because the
//! tape is built in evaluation order, walking it backwards visits every node
//! after all of its consumers, which is exactly the reverse topological order
//! required by backpropagation.

use crate::tensor::Tensor;
use crate::{Error, Result};

/// Index of a node inside a [`Graph`].
pub type NodeId = usize;

#[derive(Clone, Debug)]
enum Op {
    Leaf,
    Add,
    Sub,
    Mul,
    Div,
    AddScalarConst,
    MulScalarConst(f64),
    AddScalarNode,
    AddBias,
    MatMul,
    Exp,
    Log,
    Relu,
    Sigmoid,
    Tanh,
    SumAll,
    MeanAll,
    BceWithLogits { targets: Tensor, scale: f64 },
    CrossEntropy { labels: Vec<usize>, scale: f64 },
}

#[derive(Clone, Debug)]
struct Node {
    value: Tensor,
    grad: Tensor,
    op: Op,
    inputs: Vec<NodeId>,
}

/// An append-only computation graph.
///
/// Parameters are ordinary leaves. Rebuild the graph for each optimization
/// step; this keeps parameter updates outside the graph and avoids retaining
/// stale intermediate values.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    nodes: Vec<Node>,
}

impl Graph {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Adds a leaf tensor (a parameter or a constant input).
    pub fn leaf(&mut self, value: Tensor) -> NodeId {
        let grad = Tensor::zeros(value.shape().to_vec())
            .expect("the shape of a valid tensor is always valid");
        self.push(value, Op::Leaf, Vec::new())
    }

    pub fn value(&self, id: NodeId) -> &Tensor {
        &self.nodes[id].value
    }

    pub fn grad(&self, id: NodeId) -> &Tensor {
        &self.nodes[id].grad
    }

    pub fn add(&mut self, left: NodeId, right: NodeId) -> Result<NodeId> {
        let value = self.value(left).add(self.value(right))?;
        Ok(self.push(value, Op::Add, vec![left, right]))
    }

    pub fn sub(&mut self, left: NodeId, right: NodeId) -> Result<NodeId> {
        let value = self.value(left).sub(self.value(right))?;
        Ok(self.push(value, Op::Sub, vec![left, right]))
    }

    pub fn mul(&mut self, left: NodeId, right: NodeId) -> Result<NodeId> {
        let value = self.value(left).mul(self.value(right))?;
        Ok(self.push(value, Op::Mul, vec![left, right]))
    }

    pub fn div(&mut self, left: NodeId, right: NodeId) -> Result<NodeId> {
        let value = self.value(left).div(self.value(right))?;
        Ok(self.push(value, Op::Div, vec![left, right]))
    }

    /// Adds a constant scalar (no gradient flows into the constant).
    pub fn add_scalar(&mut self, input: NodeId, scalar: f64) -> NodeId {
        let value = self.value(input).add_scalar(scalar);
        self.push(value, Op::AddScalarConst, vec![input])
    }

    /// Multiplies by a constant scalar.
    pub fn mul_scalar(&mut self, input: NodeId, scalar: f64) -> NodeId {
        let value = self.value(input).mul_scalar(scalar);
        self.push(value, Op::MulScalarConst(scalar), vec![input])
    }

    /// Adds a scalar-valued node to every element. The scalar node receives
    /// the sum of the incoming gradients.
    pub fn add_scalar_node(&mut self, input: NodeId, scalar: NodeId) -> Result<NodeId> {
        let scalar_value = self.value(scalar).scalar_value()?;
        let value = self.value(input).add_scalar(scalar_value);
        Ok(self.push(value, Op::AddScalarNode, vec![input, scalar]))
    }

    /// Adds a per-column bias vector to a rank-2 input.
    pub fn add_bias(&mut self, input: NodeId, bias: NodeId) -> Result<NodeId> {
        let value = self.value(input).add_bias(self.value(bias))?;
        Ok(self.push(value, Op::AddBias, vec![input, bias]))
    }

    pub fn matmul(&mut self, left: NodeId, right: NodeId) -> Result<NodeId> {
        let value = self.value(left).matmul(self.value(right))?;
        Ok(self.push(value, Op::MatMul, vec![left, right]))
    }

    pub fn exp(&mut self, input: NodeId) -> NodeId {
        let value = self.value(input).exp();
        self.push(value, Op::Exp, vec![input])
    }

    pub fn log(&mut self, input: NodeId) -> NodeId {
        let value = self.value(input).ln();
        self.push(value, Op::Log, vec![input])
    }

    pub fn relu(&mut self, input: NodeId) -> NodeId {
        let value = self.value(input).relu();
        self.push(value, Op::Relu, vec![input])
    }

    pub fn sigmoid(&mut self, input: NodeId) -> NodeId {
        let value = self.value(input).sigmoid();
        self.push(value, Op::Sigmoid, vec![input])
    }

    pub fn tanh(&mut self, input: NodeId) -> NodeId {
        let value = self.value(input).tanh();
        self.push(value, Op::Tanh, vec![input])
    }

    pub fn sum_all(&mut self, input: NodeId) -> NodeId {
        let value = Tensor::scalar(self.value(input).sum_all());
        self.push(value, Op::SumAll, vec![input])
    }

    pub fn mean_all(&mut self, input: NodeId) -> NodeId {
        let value = Tensor::scalar(self.value(input).mean_all());
        self.push(value, Op::MeanAll, vec![input])
    }

    /// Mean binary cross-entropy computed from logits.
    pub fn bce_with_logits(&mut self, logits: NodeId, targets: &Tensor) -> Result<NodeId> {
        let input = self.value(logits);
        if input.shape() != targets.shape() {
            return Err(Error::shape(format!(
                "bce logits shape {:?} differs from targets shape {:?}",
                input.shape(),
                targets.shape()
            )));
        }
        if input.numel() == 0 {
            return Err(Error::input("bce requires a non-empty tensor"));
        }
        let loss: f64 = input
            .data()
            .iter()
            .zip(targets.data().iter())
            .map(|(&logit, &target)| {
                // max(x, 0) - x*y + log(1 + exp(-|x|))
                logit.max(0.0) - logit * target + (-logit.abs()).exp().ln_1p()
            })
            .sum::<f64>()
            / input.numel() as f64;
        let scale = 1.0 / input.numel() as f64;
        Ok(self.push(
            Tensor::scalar(loss),
            Op::BceWithLogits {
                targets: targets.clone(),
                scale,
            },
            vec![logits],
        ))
    }

    /// Mean cross-entropy over rows of a `[batch, classes]` logits tensor.
    pub fn cross_entropy(&mut self, logits: NodeId, labels: &[usize]) -> Result<NodeId> {
        let input = self.value(logits);
        if input.rank() != 2 {
            return Err(Error::shape(format!(
                "cross_entropy requires rank-2 logits, received {:?}",
                input.shape()
            )));
        }
        let (rows, classes) = (input.shape()[0], input.shape()[1]);
        if labels.len() != rows {
            return Err(Error::shape(format!(
                "received {} labels for {} logits rows",
                labels.len(),
                rows
            )));
        }
        if rows == 0 || classes == 0 {
            return Err(Error::input("cross_entropy requires non-empty logits"));
        }
        let mut total = 0.0;
        for (row, &label) in labels.iter().enumerate() {
            if label >= classes {
                return Err(Error::input(format!(
                    "label {label} is out of range for {classes} classes"
                )));
            }
            let offset = row * classes;
            let max = input.data()[offset..offset + classes]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = input.data()[offset..offset + classes]
                .iter()
                .map(|value| (value - max).exp())
                .sum();
            let log_sum_exp = max + sum_exp.ln();
            total += log_sum_exp - input.data()[offset + label];
        }
        let loss = total / rows as f64;
        Ok(self.push(
            Tensor::scalar(loss),
            Op::CrossEntropy {
                labels: labels.to_vec(),
                scale: 1.0 / rows as f64,
            },
            vec![logits],
        ))
    }

    /// Runs reverse-mode differentiation from `root`.
    ///
    /// Gradients are reset first. Calling this repeatedly on the same graph
    /// reuses the stored intermediate values.
    pub fn backward(&mut self, root: NodeId) -> Result<()> {
        if root >= self.nodes.len() {
            return Err(Error::input(format!(
                "node {root} does not exist in a graph with {} nodes",
                self.nodes.len()
            )));
        }
        self.zero_grads();
        let root_shape = self.nodes[root].value.shape().to_vec();
        self.nodes[root].grad = Tensor::ones(root_shape)?;

        for index in (0..=root).rev() {
            let (op, inputs, grad) = {
                let node = &self.nodes[index];
                (node.op.clone(), node.inputs.clone(), node.grad.clone())
            };
            if inputs.is_empty() {
                continue;
            }
            match op {
                Op::Leaf => {}
                Op::Add => {
                    self.accumulate(inputs[0], grad.clone())?;
                    self.accumulate(inputs[1], grad)?;
                }
                Op::Sub => {
                    self.accumulate(inputs[0], grad.clone())?;
                    self.accumulate(inputs[1], grad.neg())?;
                }
                Op::Mul => {
                    let left = self.nodes[inputs[0]].value.clone();
                    let right = self.nodes[inputs[1]].value.clone();
                    self.accumulate(inputs[0], grad.mul(&right)?)?;
                    self.accumulate(inputs[1], grad.mul(&left)?)?;
                }
                Op::Div => {
                    let left = self.nodes[inputs[0]].value.clone();
                    let right = self.nodes[inputs[1]].value.clone();
                    let grad_left = grad.div(&right)?;
                    let grad_right = grad
                        .mul(&left)?
                        .div(&right.mul(&right)?)?
                        .neg();
                    self.accumulate(inputs[0], grad_left)?;
                    self.accumulate(inputs[1], grad_right)?;
                }
                Op::AddScalarConst => {
                    self.accumulate(inputs[0], grad)?;
                }
                Op::MulScalarConst(scalar) => {
                    self.accumulate(inputs[0], grad.mul_scalar(scalar))?;
                }
                Op::AddScalarNode => {
                    let bias_shape = self.nodes[inputs[1]].value.shape().to_vec();
                    let total = grad.sum_all();
                    self.accumulate(inputs[0], grad)?;
                    self.accumulate(inputs[1], Tensor::filled(bias_shape, total)?)?;
                }
                Op::AddBias => {
                    let bias_shape = self.nodes[inputs[1]].value.shape().to_vec();
                    let bias_numel = self.nodes[inputs[1]].value.numel();
                    self.accumulate(inputs[0], grad.clone())?;
                    let bias_grad = if bias_numel == 1 {
                        Tensor::filled(bias_shape, grad.sum_all())?
                    } else {
                        grad.sum_rows()?
                    };
                    self.accumulate(inputs[1], bias_grad)?;
                }
                Op::MatMul => {
                    let left = self.nodes[inputs[0]].value.clone();
                    let right = self.nodes[inputs[1]].value.clone();
                    let grad_left = matmul_left_gradient(&grad, &right)?;
                    let grad_right = matmul_right_gradient(&left, &grad)?;
                    self.accumulate(inputs[0], grad_left)?;
                    self.accumulate(inputs[1], grad_right)?;
                }
                Op::Exp => {
                    let output = self.nodes[index].value.clone();
                    self.accumulate(inputs[0], grad.mul(&output)?)?;
                }
                Op::Log => {
                    let input = self.nodes[inputs[0]].value.clone();
                    self.accumulate(inputs[0], grad.div(&input)?)?;
                }
                Op::Relu => {
                    let mask = self.nodes[index].value.map(|value| {
                        if value > 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    });
                    self.accumulate(inputs[0], grad.mul(&mask)?)?;
                }
                Op::Sigmoid => {
                    let output = self.nodes[index].value.clone();
                    let derivative = output.map(|value| value * (1.0 - value));
                    self.accumulate(inputs[0], grad.mul(&derivative)?)?;
                }
                Op::Tanh => {
                    let output = self.nodes[index].value.clone();
                    let derivative = output.map(|value| 1.0 - value * value);
                    self.accumulate(inputs[0], grad.mul(&derivative)?)?;
                }
                Op::SumAll => {
                    let input_shape = self.nodes[inputs[0]].value.shape().to_vec();
                    let total = grad.scalar_value()?;
                    self.accumulate(inputs[0], Tensor::filled(input_shape, total)?)?;
                }
                Op::MeanAll => {
                    let input_shape = self.nodes[inputs[0]].value.shape().to_vec();
                    let numel = self.nodes[inputs[0]].value.numel() as f64;
                    let total = grad.scalar_value()? / numel;
                    self.accumulate(inputs[0], Tensor::filled(input_shape, total)?)?;
                }
                Op::BceWithLogits { targets, scale } => {
                    let logits = self.nodes[inputs[0]].value.clone();
                    let delta = logits
                        .sigmoid()
                        .sub(&targets)?
                        .mul_scalar(scale);
                    self.accumulate(inputs[0], delta)?;
                }
                Op::CrossEntropy { labels, scale } => {
                    let logits = self.nodes[inputs[0]].value.clone();
                    let (rows, classes) = (logits.shape()[0], logits.shape()[1]);
                    let mut delta = Tensor::zeros(logits.shape().to_vec())?;
                    for (row, &label) in labels.iter().enumerate() {
                        let offset = row * classes;
                        let slice = &logits.data()[offset..offset + classes];
                        let max = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exp_sum: f64 = slice.iter().map(|value| (value - max).exp()).sum();
                        for class in 0..classes {
                            let probability = (slice[class] - max).exp() / exp_sum;
                            delta.data_mut()[offset + class] = probability * scale;
                        }
                        delta.data_mut()[offset + label] -= scale;
                    }
                    self.accumulate(inputs[0], delta)?;
                }
            }
        }
        Ok(())
    }

    fn push(&mut self, value: Tensor, op: Op, inputs: Vec<NodeId>) -> NodeId {
        let grad = Tensor::zeros(value.shape().to_vec())
            .expect("the shape of a valid tensor is always valid");
        self.nodes.push(Node {
            value,
            grad,
            op,
            inputs,
        });
        self.nodes.len() - 1
    }

    fn accumulate(&mut self, id: NodeId, delta: Tensor) -> Result<()> {
        self.nodes[id].grad.add_assign(&delta)
    }

    fn zero_grads(&mut self) {
        for node in &mut self.nodes {
            for value in node.grad.data_mut() {
                *value = 0.0;
            }
        }
    }
}

/// Computes `grad_output * right^T` for a matrix product.
///
/// `grad_output` has shape `[m, n]`, `right` has shape `[k, n]`, and the
/// result has shape `[m, k]`.
fn matmul_left_gradient(grad_output: &Tensor, right: &Tensor) -> Result<Tensor> {
    let (rows, inner) = (grad_output.shape()[0], grad_output.shape()[1]);
    let (right_rows, right_cols) = (right.shape()[0], right.shape()[1]);
    if inner != right_cols {
        return Err(Error::shape("matmul gradient has incompatible dimensions"));
    }
    let mut data = vec![0.0f64; rows * right_rows];
    for row in 0..rows {
        for col in 0..right_rows {
            let mut total = 0.0;
            for step in 0..inner {
                total += grad_output.data()[row * inner + step]
                    * right.data()[col * right_cols + step];
            }
            data[row * right_rows + col] = total;
        }
    }
    Ok(Tensor::new(data, vec![rows, right_rows])?)
}

/// Computes `left^T * grad_output` for a matrix product.
fn matmul_right_gradient(left: &Tensor, grad_output: &Tensor) -> Result<Tensor> {
    let (left_rows, left_cols) = (left.shape()[0], left.shape()[1]);
    let (rows, cols) = (grad_output.shape()[0], grad_output.shape()[1]);
    if left_rows != rows {
        return Err(Error::shape("matmul gradient has incompatible dimensions"));
    }
    let mut data = vec![0.0f64; left_cols * cols];
    for col in 0..left_cols {
        for out_col in 0..cols {
            let mut total = 0.0;
            for row in 0..rows {
                total += left.data()[row * left_cols + col]
                    * grad_output.data()[row * cols + out_col];
            }
            data[col * cols + out_col] = total;
        }
    }
    Ok(Tensor::new(data, vec![left_cols, cols])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_rule() {
        let mut graph = Graph::new();
        let x = graph.leaf(Tensor::scalar(3.0));
        let y = graph.leaf(Tensor::scalar(4.0));
        let z = graph.mul(x, y).unwrap();
        graph.backward(z).unwrap();
        assert_eq!(graph.grad(x).scalar_value().unwrap(), 4.0);
        assert_eq!(graph.grad(y).scalar_value().unwrap(), 3.0);
    }

    #[test]
    fn chain_of_operations() {
        // z = (x + y)^2 with x=2, y=3 -> dz/dx = 10, dz/dy = 10
        let mut graph = Graph::new();
        let x = graph.leaf(Tensor::scalar(2.0));
        let y = graph.leaf(Tensor::scalar(3.0));
        let sum = graph.add(x, y).unwrap();
        let square = graph.mul(sum, sum).unwrap();
        graph.backward(square).unwrap();
        assert_eq!(graph.grad(x).scalar_value().unwrap(), 10.0);
        assert_eq!(graph.grad(y).scalar_value().unwrap(), 10.0);
    }

    #[test]
    fn invalid_node_is_rejected() {
        let mut graph = Graph::new();
        assert!(graph.backward(3).is_err());
    }
}
