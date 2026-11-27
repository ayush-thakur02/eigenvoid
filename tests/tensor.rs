// SPDX-License-Identifier: MIT
//! Public API tests for tensor construction and arithmetic.

use gradient_lab::tensor::Tensor;

#[test]
fn construction_validates_element_count() {
    assert!(Tensor::new(vec![1.0, 2.0], vec![2]).is_ok());
    assert!(Tensor::new(vec![1.0, 2.0], vec![3]).is_err());
    assert!(Tensor::new(vec![1.0], vec![2, 2]).is_err());
}

#[test]
fn matmul_known_product() {
    let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let b = Tensor::new(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]).unwrap();
    let product = a.matmul(&b).unwrap();
    assert_eq!(product.shape(), &[2, 2]);
    assert_eq!(product.data(), &[58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn matmul_rejects_inner_dimension_mismatch() {
    let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let b = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
    assert!(a.matmul(&b).is_err());
}

#[test]
fn bias_broadcasting_is_explicit() {
    let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let scalar = x.add_bias(&Tensor::scalar(2.0)).unwrap();
    assert_eq!(scalar.data(), &[3.0, 4.0, 5.0, 6.0]);
    let vector = x
        .add_bias(&Tensor::new(vec![10.0, 20.0], vec![2]).unwrap())
        .unwrap();
    assert_eq!(vector.data(), &[11.0, 22.0, 13.0, 24.0]);
    assert!(x
        .add_bias(&Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap())
        .is_err());
}

#[test]
fn sum_rows_and_mean() {
    let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    assert_eq!(x.sum_rows().unwrap().data(), &[5.0, 7.0, 9.0]);
    assert!((x.mean_all() - 3.5).abs() < 1e-12);
    assert!((x.sum_all() - 21.0).abs() < 1e-12);
}

#[test]
fn elementwise_shape_mismatch_is_rejected() {
    let a = Tensor::new(vec![1.0, 2.0], vec![2]).unwrap();
    let b = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
    assert!(a.add(&b).is_err());
    assert!(a.mul(&b).is_err());
}

#[test]
fn sigmoid_is_numerically_stable() {
    let values = Tensor::new(vec![-1000.0, 0.0, 1000.0], vec![3]).unwrap();
    let result = values.sigmoid();
    assert_eq!(result.data()[0], 0.0);
    assert!((result.data()[1] - 0.5).abs() < 1e-12);
    assert_eq!(result.data()[2], 1.0);
}
