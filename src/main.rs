// SPDX-License-Identifier: MIT
//! Command-line interface for the models and a small gradient-check demo.

use std::collections::HashMap;
use std::path::PathBuf;

use gradient_lab::graph::Graph;
use gradient_lab::io::save_model;
use gradient_lab::kmeans::KMeans;
use gradient_lab::models::{
    make_blobs, make_linear_data, make_logistic_data, LinearRegression, LogisticRegression,
    SoftmaxRegression,
};
use gradient_lab::optim::{Adam, Sgd};
use gradient_lab::rng::Rng;
use gradient_lab::tensor::Tensor;
use gradient_lab::Result;

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }
    let options = parse_options(&args[2..]);
    match args[1].as_str() {
        "train-linear" => train_linear(&options),
        "train-logistic" => train_logistic(&options),
        "train-softmax" => train_softmax(&options),
        "kmeans" => run_kmeans(&options),
        "gradcheck" => gradcheck_demo(),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(gradient_lab::Error::input(format!(
            "unknown command {other:?}; run with --help"
        ))),
    }
}

fn train_linear(options: &HashMap<String, String>) -> Result<()> {
    let samples = usize_option(options, "--samples", 256)?;
    let features = usize_option(options, "--features", 4)?;
    let epochs = usize_option(options, "--epochs", 200)?;
    let seed = u64_option(options, "--seed", 42)?;
    let lr = f64_option(options, "--lr", 0.05)?;
    let momentum = f64_option(options, "--momentum", 0.9)?;
    let optimizer_name = options
        .get("--optimizer")
        .map(String::as_str)
        .unwrap_or("sgd");

    let mut rng = Rng::seeded(seed);
    let (x, y, _) = make_linear_data(samples, features, 0.05, &mut rng);
    let mut model = LinearRegression::new(features, &mut rng);
    let losses = match optimizer_name {
        "sgd" => {
            let mut optimizer = Sgd::new(lr, momentum)?;
            model.fit(&x, &y, epochs, &mut optimizer)?
        }
        "adam" => {
            let mut optimizer = Adam::new(lr)?;
            model.fit(&x, &y, epochs, &mut optimizer)?
        }
        other => {
            return Err(gradient_lab::Error::input(format!(
                "unknown optimizer {other:?}"
            )))
        }
    };
    println!(
        "command=train-linear samples={samples} features={features} epochs={epochs} optimizer={optimizer_name}"
    );
    println!("epoch,loss");
    print_losses(&losses, 10);
    println!("final_loss={:.6}", losses.last().copied().unwrap_or(f64::NAN));
    println!("weights={:?}", model.w.data());
    println!("bias={:.6}", model.b.scalar_value()?);
    if let Some(path) = options.get("--out") {
        save_model(
            &PathBuf::from(path.as_str()),
            "linear",
            &[("w", &model.w), ("b", &model.b)],
        )?;
        println!("saved={path}");
    }
    Ok(())
}

fn train_logistic(options: &HashMap<String, String>) -> Result<()> {
    let samples = usize_option(options, "--samples", 512)?;
    let epochs = usize_option(options, "--epochs", 200)?;
    let seed = u64_option(options, "--seed", 42)?;
    let lr = f64_option(options, "--lr", 0.1)?;

    let mut rng = Rng::seeded(seed);
    let (x, y) = make_logistic_data(samples, &mut rng);
    let mut model = LogisticRegression::new(2, &mut rng);
    let mut optimizer = Sgd::new(lr, 0.9)?;
    let losses = model.fit(&x, &y, epochs, &mut optimizer)?;
    let predictions = model.predict(&x)?;
    let correct = predictions
        .iter()
        .enumerate()
        .filter(|(index, prediction)| {
            let target = usize::from(y.data()[*index] >= 0.5);
            **prediction == target
        })
        .count();
    let accuracy = correct as f64 / samples as f64;

    println!("command=train-logistic samples={samples} epochs={epochs}");
    println!("epoch,loss");
    print_losses(&losses, 10);
    println!("final_loss={:.6}", losses.last().copied().unwrap_or(f64::NAN));
    println!("train_accuracy={accuracy:.4}");
    if let Some(path) = options.get("--out") {
        save_model(
            &PathBuf::from(path.as_str()),
            "logistic",
            &[("w", &model.w), ("b", &model.b)],
        )?;
        println!("saved={path}");
    }
    Ok(())
}

fn train_softmax(options: &HashMap<String, String>) -> Result<()> {
    let samples = usize_option(options, "--samples", 300)?;
    let classes = usize_option(options, "--classes", 3)?;
    let epochs = usize_option(options, "--epochs", 150)?;
    let seed = u64_option(options, "--seed", 7)?;
    let lr = f64_option(options, "--lr", 0.1)?;

    let mut rng = Rng::seeded(seed);
    let (x, labels, _) = make_blobs(samples, classes, 0.8, &mut rng);
    let mut model = SoftmaxRegression::new(x.shape()[1], classes, &mut rng)?;
    let mut optimizer = Adam::new(lr)?;
    let losses = model.fit(&x, &labels, epochs, &mut optimizer)?;
    let predictions = model.predict(&x)?;
    let correct = predictions
        .iter()
        .zip(labels.iter())
        .filter(|(prediction, label)| prediction == label)
        .count();
    let accuracy = correct as f64 / samples as f64;

    println!("command=train-softmax samples={samples} classes={classes} epochs={epochs}");
    println!("epoch,loss");
    print_losses(&losses, 10);
    println!("final_loss={:.6}", losses.last().copied().unwrap_or(f64::NAN));
    println!("train_accuracy={accuracy:.4}");
    if let Some(path) = options.get("--out") {
        save_model(
            &PathBuf::from(path.as_str()),
            "softmax",
            &[("w", &model.w), ("b", &model.b)],
        )?;
        println!("saved={path}");
    }
    Ok(())
}

fn run_kmeans(options: &HashMap<String, String>) -> Result<()> {
    let points = usize_option(options, "--points", 300)?;
    let clusters = usize_option(options, "--clusters", 3)?;
    let iterations = usize_option(options, "--iters", 50)?;
    let seed = u64_option(options, "--seed", 7)?;
    let spread = f64_option(options, "--spread", 0.8)?;

    let mut rng = Rng::seeded(seed);
    let (x, _, _) = make_blobs(points, clusters, spread, &mut rng);
    let mut model = KMeans::new(clusters, iterations, 1e-6)?;
    let assignments = model.fit(&x, &mut rng)?;
    let mut counts = vec![0usize; clusters];
    for assignment in &assignments {
        counts[*assignment] += 1;
    }
    println!(
        "command=kmeans points={points} clusters={clusters} iterations={} ",
        model.history.len()
    );
    println!("inertia={:.6}", model.inertia);
    println!("cluster_sizes={counts:?}");
    if let Some(centroids) = &model.centroids {
        println!("centroids={:?}", centroids.data());
        if let Some(path) = options.get("--out") {
            save_model(&PathBuf::from(path.as_str()), "kmeans", &[("centroids", centroids)])?;
            println!("saved={path}");
        }
    }
    Ok(())
}

/// Compares analytic gradients with central finite differences on a small
/// composition of `exp`, `mul`, `add`, `tanh`, and `mean`.
fn gradcheck_demo() -> Result<()> {
    let x_values = [0.3, -0.7, 1.2];
    let y_values = [0.5, 1.5, -0.5];

    let mut graph = Graph::new();
    let x = graph.leaf(Tensor::new(x_values.to_vec(), vec![3])?);
    let y = graph.leaf(Tensor::new(y_values.to_vec(), vec![3])?);
    let exp = graph.exp(x);
    let product = graph.mul(exp, y)?;
    let tanh = graph.tanh(x);
    let sum = graph.add(product, tanh)?;
    let loss = graph.mean_all(sum);
    graph.backward(loss)?;

    let analytic_x = graph.grad(x).data().to_vec();
    let analytic_y = graph.grad(y).data().to_vec();
    let epsilon = 1e-6f64;

    let mut numeric_x = vec![0.0; x_values.len()];
    let mut numeric_y = vec![0.0; y_values.len()];
    for index in 0..x_values.len() {
        let mut plus = x_values;
        let mut minus = x_values;
        plus[index] += epsilon;
        minus[index] -= epsilon;
        numeric_x[index] =
            (objective(&plus, &y_values) - objective(&minus, &y_values)) / (2.0 * epsilon);

        let mut plus_y = y_values;
        let mut minus_y = y_values;
        plus_y[index] += epsilon;
        minus_y[index] -= epsilon;
        numeric_y[index] =
            (objective(&x_values, &plus_y) - objective(&x_values, &minus_y)) / (2.0 * epsilon);
    }

    let mut max_error = 0.0f64;
    for index in 0..x_values.len() {
        max_error = max_error.max((analytic_x[index] - numeric_x[index]).abs());
        max_error = max_error.max((analytic_y[index] - numeric_y[index]).abs());
    }
    println!("command=gradcheck epsilon={epsilon} max_abs_error={max_error:.3e}");
    println!("analytic_dx={analytic_x:?}");
    println!("numeric_dx={numeric_x:?}");
    println!("analytic_dy={analytic_y:?}");
    println!("numeric_dy={numeric_y:?}");
    Ok(())
}

fn objective(x: &[f64; 3], y: &[f64; 3]) -> f64 {
    (0..3)
        .map(|index| x[index].exp() * y[index] + x[index].tanh())
        .sum::<f64>()
        / 3.0
}

fn print_losses(losses: &[f64], every: usize) {
    for (index, loss) in losses.iter().enumerate() {
        let epoch = index + 1;
        if index == 0 || epoch % every == 0 || epoch == losses.len() {
            println!("{epoch},{loss:.6}");
        }
    }
}

fn parse_options(args: &[String]) -> HashMap<String, String> {
    let mut options = HashMap::new();
    let mut index = 0;
    while index < args.len() {
        if args[index].starts_with("--") && index + 1 < args.len() {
            options.insert(args[index].clone(), args[index + 1].clone());
            index += 2;
        } else {
            index += 1;
        }
    }
    options
}

fn usize_option(
    options: &HashMap<String, String>,
    name: &str,
    default: usize,
) -> Result<usize> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| gradient_lab::Error::input(format!("{name} must be an integer"))),
        None => Ok(default),
    }
}

fn u64_option(options: &HashMap<String, String>, name: &str, default: u64) -> Result<u64> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| gradient_lab::Error::input(format!("{name} must be an integer"))),
        None => Ok(default),
    }
}

fn f64_option(options: &HashMap<String, String>, name: &str, default: f64) -> Result<f64> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| gradient_lab::Error::input(format!("{name} must be numeric"))),
        None => Ok(default),
    }
}

fn print_usage() {
    println!(
        "\
gradient-lab — reverse-mode autodiff and classical models

USAGE:
  gradient-lab <command> [options]

COMMANDS:
  train-linear     Fit linear regression
  train-logistic   Fit binary logistic regression
  train-softmax    Fit multinomial logistic regression
  kmeans           Run Lloyd's algorithm with k-means++ seeding
  gradcheck        Compare analytic and finite-difference gradients
  help             Show this message

COMMON OPTIONS:
  --samples N      Number of synthetic samples
  --features N     Number of input features (linear only)
  --epochs N       Training epochs
  --classes N      Number of classes (softmax only)
  --points N       Number of points (kmeans only)
  --clusters N     Number of clusters (kmeans only)
  --iters N        Maximum Lloyd iterations
  --lr F           Learning rate
  --momentum F     SGD momentum
  --optimizer NAME sgd or adam (linear only)
  --seed N         Deterministic random seed
  --out PATH       Save the fitted parameters

All examples use synthetic data generated locally; no downloads are required."
    );
}
