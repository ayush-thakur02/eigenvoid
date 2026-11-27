// SPDX-License-Identifier: MIT
//! End-to-end tests for the models, synthetic data, and serialization.

use std::time::{SystemTime, UNIX_EPOCH};

use gradient_lab::io::{load_model, save_model};
use gradient_lab::kmeans::KMeans;
use gradient_lab::models::{
    make_linear_data, make_logistic_data, LinearRegression, LogisticRegression,
    SoftmaxRegression,
};
use gradient_lab::optim::{Adam, Sgd};
use gradient_lab::rng::Rng;
use gradient_lab::tensor::Tensor;

#[test]
fn linear_regression_reduces_loss() {
    let mut rng = Rng::seeded(42);
    let (x, y, _) = make_linear_data(128, 3, 0.01, &mut rng);
    let mut model = LinearRegression::new(3, &mut rng);
    let mut optimizer = Sgd::new(0.05, 0.9).unwrap();
    let losses = model.fit(&x, &y, 300, &mut optimizer).unwrap();

    assert_eq!(losses.len(), 300);
    assert!(losses.last().unwrap() < losses.first().unwrap());
    assert!(*losses.last().unwrap() < 0.01);
}

#[test]
fn logistic_regression_separates_synthetic_data() {
    let mut rng = Rng::seeded(7);
    let (x, y) = make_logistic_data(512, &mut rng);
    let mut model = LogisticRegression::new(2, &mut rng);
    let mut optimizer = Sgd::new(0.2, 0.9).unwrap();
    let losses = model.fit(&x, &y, 250, &mut optimizer).unwrap();
    assert!(losses.last().unwrap() < losses.first().unwrap());

    let predictions = model.predict(&x).unwrap();
    let correct = predictions
        .iter()
        .enumerate()
        .filter(|(index, prediction)| {
            let target = usize::from(y.data()[*index] >= 0.5);
            **prediction == target
        })
        .count();
    let accuracy = correct as f64 / predictions.len() as f64;
    assert!(accuracy > 0.85, "unexpected accuracy {accuracy}");
}

#[test]
fn softmax_regression_classifies_separated_blobs() {
    let mut rng = Rng::seeded(3);
    let centers = [[-5.0, 0.0], [5.0, 0.0], [0.0, 5.0]];
    let mut features = Vec::new();
    let mut labels = Vec::new();
    for (label, center) in centers.iter().enumerate() {
        for _ in 0..60 {
            features.push(center[0] + 0.35 * rng.normal());
            features.push(center[1] + 0.35 * rng.normal());
            labels.push(label);
        }
    }
    let x = Tensor::new(features, vec![180, 2]).unwrap();
    let mut model = SoftmaxRegression::new(2, 3, &mut rng).unwrap();
    let mut optimizer = Adam::new(0.05).unwrap();
    let losses = model.fit(&x, &labels, 150, &mut optimizer).unwrap();
    assert!(losses.last().unwrap() < losses.first().unwrap());

    let predictions = model.predict(&x).unwrap();
    let correct = predictions
        .iter()
        .zip(labels.iter())
        .filter(|(prediction, label)| prediction == label)
        .count();
    assert!(correct as f64 / labels.len() as f64 > 0.9);
}

#[test]
fn kmeans_handles_three_separated_clusters() {
    let mut rng = Rng::seeded(12);
    let centers = [[-5.0, 0.0], [5.0, 0.0], [0.0, 5.0]];
    let mut features = Vec::new();
    let mut labels = Vec::new();
    for (label, center) in centers.iter().enumerate() {
        for _ in 0..30 {
            features.push(center[0] + 0.2 * rng.normal());
            features.push(center[1] + 0.2 * rng.normal());
            labels.push(label);
        }
    }
    let x = Tensor::new(features, vec![90, 2]).unwrap();
    let mut model = KMeans::new(3, 50, 1e-8).unwrap();
    let assignments = model.fit(&x, &mut rng).unwrap();
    let mut majority = vec![usize::MAX; 3];
    for (label, assignment) in labels.iter().zip(assignments.iter()) {
        if majority[*label] == usize::MAX {
            majority[*label] = *assignment;
        }
    }
    let mapped = labels
        .iter()
        .zip(assignments.iter())
        .filter(|(label, assignment)| majority[**label] == **assignment)
        .count();
    assert!(mapped as f64 / labels.len() as f64 > 0.95);
}

#[test]
fn model_serialization_round_trip() {
    let mut rng = Rng::seeded(1);
    let (x, y, _) = make_linear_data(32, 2, 0.0, &mut rng);
    let mut model = LinearRegression::new(2, &mut rng);
    let mut optimizer = Sgd::new(0.01, 0.0).unwrap();
    model.fit(&x, &y, 5, &mut optimizer).unwrap();

    let path = temporary_path();
    save_model(&path, "linear", &[("w", &model.w), ("b", &model.b)]).unwrap();
    let (kind, tensors) = load_model(&path).unwrap();
    assert_eq!(kind, "linear");
    assert_eq!(tensors.len(), 2);
    assert_eq!(tensors[0].0, "w");
    assert!(tensors[0].1.all_close(&model.w, 0.0));
    assert!(tensors[1].1.all_close(&model.b, 0.0));
    let _ = std::fs::remove_file(path);
}

#[test]
fn invalid_targets_are_rejected() {
    let x = Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap();
    let y = Tensor::new(vec![2.0], vec![1, 1]).unwrap();
    let mut rng = Rng::seeded(1);
    let mut model = LogisticRegression::new(2, &mut rng);
    let mut optimizer = Sgd::new(0.1, 0.0).unwrap();
    assert!(model.fit(&x, &y, 1, &mut optimizer).is_err());
}

#[test]
fn predict_rejects_wrong_feature_count() {
    let mut rng = Rng::seeded(1);
    let model = LinearRegression::new(3, &mut rng);
    let x = Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap();
    assert!(model.predict(&x).is_err());
}

fn temporary_path() -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("gradient-lab-model-{nanos}.txt"))
}
