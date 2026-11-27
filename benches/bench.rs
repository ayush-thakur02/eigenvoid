// SPDX-License-Identifier: MIT
//! A dependency-free micro-benchmark harness.
//!
//! It prints CSV so results can be collected without a plotting or benchmark
//! framework. Timings are medians of repeated runs after warmup.

use std::hint::black_box;
use std::time::Instant;

use gradient_lab::graph::Graph;
use gradient_lab::kmeans::KMeans;
use gradient_lab::models::{make_linear_data, LinearRegression};
use gradient_lab::optim::Sgd;
use gradient_lab::rng::Rng;
use gradient_lab::tensor::Tensor;

fn main() {
    println!("benchmark,dimension,median_ms,p95_ms,arch,os");
    println!(
        "environment,0,0,0,{},{}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );

    for &size in &[64usize, 128, 256, 512] {
        let a = deterministic_matrix(size, size, 0.1);
        let b = deterministic_matrix(size, size, 0.2);
        measure("matmul_f64", size, 5, || {
            black_box(a.matmul(&b).unwrap());
        });
    }

    for &size in &[1024usize, 16_384, 262_144] {
        let a = Tensor::from_vec((0..size).map(|index| index as f64 * 1e-4).collect());
        let b = Tensor::from_vec((0..size).map(|index| (index as f64 * 0.5).cos()).collect());
        measure("elementwise_add", size, 9, || {
            black_box(a.add(&b).unwrap());
        });
        measure("elementwise_mul", size, 9, || {
            black_box(a.mul(&b).unwrap());
        });
    }

    let mut rng = Rng::seeded(42);
    let (x, y, _) = make_linear_data(256, 8, 0.01, &mut rng);
    for &epochs in &[1usize, 10] {
        let mut model = LinearRegression::new(8, &mut rng);
        let mut optimizer = Sgd::new(0.01, 0.9).unwrap();
        measure("linear_train_steps", epochs, 3, || {
            black_box(model.fit(&x, &y, epochs, &mut optimizer).unwrap());
        });
    }

    for &points in &[1000usize, 5000] {
        let (blobs, _, _) = gradient_lab::models::make_blobs(points, 4, 0.5, &mut rng);
        measure("kmeans_iterations", points, 3, || {
            let mut model = KMeans::new(4, 10, 1e-9).unwrap();
            black_box(model.fit(&blobs, &mut rng).unwrap());
        });
    }

    measure("backward_composite", 4096, 9, || {
        let mut graph = Graph::new();
        let x = graph.leaf(Tensor::from_vec(vec![0.3; 8]));
        let y = graph.leaf(Tensor::from_vec(vec![0.7; 8]));
        let product = graph.mul(x, y).unwrap();
        let tanh = graph.tanh(x);
        let sum = graph.add(product, tanh).unwrap();
        let loss = graph.mean_all(sum);
        graph.backward(loss).unwrap();
        black_box(loss);
    });
}

fn deterministic_matrix(rows: usize, cols: usize, scale: f64) -> Tensor {
    let data = (0..rows * cols)
        .map(|index| ((index as f64 + 1.0) * scale).sin())
        .collect();
    Tensor::new(data, vec![rows, cols]).expect("valid matrix")
}

fn measure<F>(name: &str, dimension: usize, repetitions: usize, mut operation: F)
where
    F: FnMut(),
{
    for _ in 0..2 {
        operation();
    }
    let mut timings = Vec::with_capacity(repetitions);
    for _ in 0..repetitions {
        let start = Instant::now();
        operation();
        timings.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = timings[timings.len() / 2];
    let p95 = timings[(timings.len() * 95 / 100).min(timings.len() - 1)];
    println!(
        "{name},{dimension},{median:.6},{p95:.6},{},{}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
}
