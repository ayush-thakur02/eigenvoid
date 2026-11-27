// SPDX-License-Identifier: MIT
//! Dense, row-major `f64` tensors with strict shape checking.
//!
//! The engine intentionally supports only the operations needed by the models
//! in this crate. That keeps every backward rule in `graph.rs` explainable.

use crate::{Error, Result};

/// A dense tensor stored in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    data: Vec<f64>,
    shape: Vec<usize>,
}

impl Tensor {
    /// Builds a tensor from data and a shape. The number of elements must
    /// match the product of the dimensions.
    pub fn new(data: Vec<f64>, shape: Vec<usize>) -> Result<Self> {
        let expected = shape_product(&shape)?;
        if expected != data.len() {
            return Err(Error::shape(format!(
                "shape {:?} requires {} elements, received {}",
                shape,
                expected,
                data.len()
            )));
        }
        Ok(Self { data, shape })
    }

    /// Builds a rank-1 tensor.
    pub fn from_vec(data: Vec<f64>) -> Self {
        let shape = vec![data.len()];
        Self { data, shape }
    }

    /// Builds a rank-0 tensor from a single value.
    pub fn scalar(value: f64) -> Self {
        Self {
            data: vec![value],
            shape: Vec::new(),
        }
    }

    /// Builds a tensor filled with zeroes.
    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        Self::filled(shape, 0.0)
    }

    /// Builds a tensor filled with ones.
    pub fn ones(shape: Vec<usize>) -> Result<Self> {
        Self::filled(shape, 1.0)
    }

    /// Builds a tensor filled with a constant.
    pub fn filled(shape: Vec<usize>, value: f64) -> Result<Self> {
        let len = shape_product(&shape)?;
        Ok(Self {
            data: vec![value; len],
            shape,
        })
    }

    /// Builds a tensor by applying a function to every row-major index.
    pub fn from_fn<F>(shape: Vec<usize>, mut f: F) -> Result<Self>
    where
        F: FnMut(&[usize]) -> f64,
    {
        let len = shape_product(&shape)?;
        let mut data = Vec::with_capacity(len);
        let mut indices = vec![0usize; shape.len()];
        for flat in 0..len {
            let mut remainder = flat;
            for axis in (0..shape.len()).rev() {
                indices[axis] = remainder % shape[axis];
                remainder /= shape[axis];
            }
            data.push(f(&indices));
        }
        Ok(Self { data, shape })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Returns the value of a rank-1 or rank-0 tensor.
    pub fn scalar_value(&self) -> Result<f64> {
        if self.data.len() == 1 {
            Ok(self.data[0])
        } else {
            Err(Error::shape(format!(
                "expected a scalar tensor, found shape {:?}",
                self.shape
            )))
        }
    }

    /// Converts an index tuple into a flat offset.
    pub fn offset(&self, indices: &[usize]) -> Result<usize> {
        if indices.len() != self.shape.len() {
            return Err(Error::shape(format!(
                "index {:?} does not match rank {}",
                indices,
                self.shape.len()
            )));
        }
        let mut offset = 0usize;
        for (axis, &index) in indices.iter().enumerate() {
            if index >= self.shape[axis] {
                return Err(Error::shape(format!(
                    "index {:?} is out of bounds for shape {:?}",
                    indices, self.shape
                )));
            }
            offset = offset * self.shape[axis] + index;
        }
        Ok(offset)
    }

    pub fn get(&self, indices: &[usize]) -> Result<f64> {
        Ok(self.data[self.offset(indices)?])
    }

    pub fn set(&mut self, indices: &[usize], value: f64) -> Result<()> {
        let offset = self.offset(indices)?;
        self.data[offset] = value;
        Ok(())
    }

    /// Elementwise addition. Shapes must match exactly.
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, |a, b| a + b)
    }

    /// Elementwise subtraction. Shapes must match exactly.
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, |a, b| a - b)
    }

    /// Elementwise multiplication. Shapes must match exactly.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, |a, b| a * b)
    }

    /// Elementwise division. Shapes must match exactly.
    pub fn div(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, |a, b| a / b)
    }

    /// Elementwise addition of a constant.
    pub fn add_scalar(&self, scalar: f64) -> Self {
        self.map(|value| value + scalar)
    }

    /// Elementwise multiplication by a constant.
    pub fn mul_scalar(&self, scalar: f64) -> Self {
        self.map(|value| value * scalar)
    }

    /// Elementwise negation.
    pub fn neg(&self) -> Self {
        self.map(|value| -value)
    }

    pub fn map<F>(&self, mut f: F) -> Self
    where
        F: FnMut(f64) -> f64,
    {
        Self {
            data: self.data.iter().copied().map(&mut f).collect(),
            shape: self.shape.clone(),
        }
    }

    pub fn exp(&self) -> Self {
        self.map(f64::exp)
    }

    pub fn ln(&self) -> Self {
        self.map(f64::ln)
    }

    pub fn sqrt(&self) -> Self {
        self.map(f64::sqrt)
    }

    pub fn relu(&self) -> Self {
        self.map(|value| value.max(0.0))
    }

    pub fn sigmoid(&self) -> Self {
        self.map(stable_sigmoid)
    }

    pub fn tanh(&self) -> Self {
        self.map(f64::tanh)
    }

    /// Sum of every element.
    pub fn sum_all(&self) -> f64 {
        self.data.iter().sum()
    }

    /// Mean of every element. Empty tensors are rejected elsewhere; this
    /// returns zero for an empty tensor to keep the method total.
    pub fn mean_all(&self) -> f64 {
        if self.data.is_empty() {
            0.0
        } else {
            self.sum_all() / self.data.len() as f64
        }
    }

    /// Matrix multiplication for rank-2 tensors.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if self.rank() != 2 || other.rank() != 2 {
            return Err(Error::shape(format!(
                "matmul requires rank-2 tensors, received {:?} and {:?}",
                self.shape, other.shape
            )));
        }
        let (m, k) = (self.shape[0], self.shape[1]);
        let (k2, n) = (other.shape[0], other.shape[1]);
        if k != k2 {
            return Err(Error::shape(format!(
                "matmul inner dimensions differ: {:?} and {:?}",
                self.shape, other.shape
            )));
        }
        let mut data = vec![0.0f64; m * n];
        for row in 0..m {
            for inner in 0..k {
                let left = self.data[row * k + inner];
                if left == 0.0 {
                    continue;
                }
                let other_row = inner * n;
                let out_row = row * n;
                for col in 0..n {
                    data[out_row + col] += left * other.data[other_row + col];
                }
            }
        }
        Ok(Self {
            data,
            shape: vec![m, n],
        })
    }

    /// Adds a bias to each row of a rank-2 tensor. The bias may be a scalar
    /// (one element) or a vector with one value per column.
    pub fn add_bias(&self, bias: &Self) -> Result<Self> {
        if self.rank() != 2 {
            return Err(Error::shape(format!(
                "add_bias requires a rank-2 input, received {:?}",
                self.shape
            )));
        }
        let (rows, cols) = (self.shape[0], self.shape[1]);
        if bias.numel() == 1 {
            let value = bias.scalar_value()?;
            return Ok(self.add_scalar(value));
        }
        if bias.rank() != 1 || bias.shape[0] != cols {
            return Err(Error::shape(format!(
                "bias shape {:?} is incompatible with input shape {:?}",
                bias.shape, self.shape
            )));
        }
        let mut data = self.data.clone();
        for row in 0..rows {
            for col in 0..cols {
                data[row * cols + col] += bias.data[col];
            }
        }
        Ok(Self {
            data,
            shape: self.shape.clone(),
        })
    }

    /// Sums each column of a rank-2 tensor, producing a rank-1 tensor.
    pub fn sum_rows(&self) -> Result<Self> {
        if self.rank() != 2 {
            return Err(Error::shape(format!(
                "sum_rows requires a rank-2 tensor, received {:?}",
                self.shape
            )));
        }
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut data = vec![0.0f64; cols];
        for row in 0..rows {
            for col in 0..cols {
                data[col] += self.data[row * cols + col];
            }
        }
        Ok(Self {
            data,
            shape: vec![cols],
        })
    }

    /// In-place addition used for gradient accumulation.
    pub fn add_assign(&mut self, other: &Self) -> Result<()> {
        if self.shape != other.shape {
            return Err(Error::shape(format!(
                "cannot accumulate gradients with shapes {:?} and {:?}",
                self.shape, other.shape
            )));
        }
        for (target, value) in self.data.iter_mut().zip(other.data.iter()) {
            *target += *value;
        }
        Ok(())
    }

    /// Returns true when all elements differ by at most `tolerance`.
    pub fn all_close(&self, other: &Self, tolerance: f64) -> bool {
        self.shape == other.shape
            && self
                .data
                .iter()
                .zip(other.data.iter())
                .all(|(a, b)| (a - b).abs() <= tolerance)
    }

    /// Largest absolute element.
    pub fn max_abs(&self) -> f64 {
        self.data
            .iter()
            .fold(0.0f64, |acc, value| acc.max(value.abs()))
    }

    fn zip_map<F>(&self, other: &Self, mut f: F) -> Result<Self>
    where
        F: FnMut(f64, f64) -> f64,
    {
        if self.shape != other.shape {
            return Err(Error::shape(format!(
                "shapes {:?} and {:?} are not compatible",
                self.shape, other.shape
            )));
        }
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| f(a, b))
            .collect();
        Ok(Self {
            data,
            shape: self.shape.clone(),
        })
    }
}

/// Numerically stable logistic sigmoid.
pub fn stable_sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn shape_product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| Error::shape(format!("shape {shape:?} overflows usize")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_mismatched_data_length() {
        assert!(Tensor::new(vec![1.0, 2.0], vec![3]).is_err());
    }

    #[test]
    fn matmul_matches_hand_calculation() {
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b = Tensor::new(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]).unwrap();
        let product = a.matmul(&b).unwrap();
        assert_eq!(product.shape(), &[2, 2]);
        assert_eq!(product.data(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn scalar_bias_and_vector_bias() {
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let scalar = x.add_bias(&Tensor::scalar(1.0)).unwrap();
        assert_eq!(scalar.data(), &[2.0, 3.0, 4.0, 5.0]);
        let vector = x
            .add_bias(&Tensor::new(vec![10.0, 20.0], vec![2]).unwrap())
            .unwrap();
        assert_eq!(vector.data(), &[11.0, 22.0, 13.0, 24.0]);
    }

    #[test]
    fn sum_rows_accumulates_columns() {
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        assert_eq!(x.sum_rows().unwrap().data(), &[4.0, 6.0]);
    }

    #[test]
    fn shape_mismatch_is_rejected() {
        let a = Tensor::new(vec![1.0, 2.0], vec![2]).unwrap();
        let b = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        assert!(a.add(&b).is_err());
    }
}
