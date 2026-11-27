# gradient-lab

A small, dependency-free automatic differentiation engine and classical machine-learning
toolkit written in Rust. The goal is to make every gradient rule inspectable: no tensor
framework, no hidden kernels, no external crates.

## Why this exists

Most introductory ML code calls a framework. This project instead implements the pieces
that frameworks hide:

- a dense tensor type with strict shape checking;
- a reverse-mode autodiff tape;
- hand-written backward rules for every operation;
- linear, logistic, and softmax regression trained with those gradients;
- k-means with k-means++ seeding;
- a deterministic PCG32 RNG and a versioned model file format.

It is a learning and reference project, not a production numerical library.

## Design overview

```text
Tensor (row-major f64, shape checked)
        |
        v
Graph: append-only tape of nodes
  leaf -> op -> op -> loss
        |
        v
backward(root): reverse topological adjoint accumulation
        |
        v
Optimizer (SGD + momentum, Adam) updates parameter tensors
```

The graph is rebuilt for each optimization step. Parameters live outside the graph, so
there is no stale-state bookkeeping and no unsafe interior mutability. The full derivation
of every backward rule is in [`docs/DESIGN.md`](docs/DESIGN.md).

### Supported operations

| Category | Operations |
|----------|------------|
| Arithmetic | add, sub, mul, div, add scalar, multiply scalar |
| Linear algebra | rank-2 matmul, per-column bias add, scalar bias add |
| Activations | ReLU, sigmoid, tanh |
| Losses | mean squared error (composed), BCE-with-logits, softmax cross-entropy |
| Reductions | sum, mean |
| Unary | exp, log |

Broadcasting is deliberately limited to explicit scalar and bias-add operations. Every
other binary operation requires identical shapes, which keeps the backward rules simple
and testable.

### Models

- `LinearRegression`: full-batch gradient descent on mean squared error.
- `LogisticRegression`: binary cross-entropy computed stably from logits.
- `SoftmaxRegression`: multinomial cross-entropy with per-row softmax.
- `KMeans`: Lloyd's algorithm with k-means++ seeding and empty-cluster repair.

Synthetic data generators (`make_linear_data`, `make_logistic_data`, `make_blobs`) make
every experiment reproducible from a seed and require no downloads.

## Build

Requirements: Rust 1.75 or newer, a C toolchain is not needed.

```bash
cargo build --release
```

The crate has no runtime or development dependencies. `cargo build` will generate
`Cargo.lock` on first use; commit it if you want fully pinned builds.

## Usage

```bash
# Linear regression on synthetic data
cargo run --release -- train-linear --samples 256 --features 4 --epochs 200 --seed 42

# Logistic regression, saving the fitted parameters
cargo run --release -- train-logistic --samples 512 --epochs 200 --out logistic.model

# Three-class softmax regression
cargo run --release -- train-softmax --samples 300 --classes 3 --epochs 150

# k-means on synthetic blobs
cargo run --release -- kmeans --points 300 --clusters 3 --iters 50 --seed 7

# Compare analytic and finite-difference gradients
cargo run --release -- gradcheck
```

Run `cargo run --release -- help` for the complete option list. Options use plain
`--name value` pairs; unknown options are ignored and the defaults apply.

### Example output

The following is **illustrative** and was **not** produced by executing the code in this
authoring environment. Exact values depend on the compiler, platform, and seed.

```text
$ cargo run --release -- train-linear --samples 256 --features 4 --epochs 100 --seed 42
command=train-linear samples=256 features=4 epochs=100 optimizer=sgd
epoch,loss
1,4.912345
10,0.083211
20,0.006104
...
100,0.000118
final_loss=0.000118
weights=[...]
bias=0.012345
```

```text
$ cargo run --release -- gradcheck
command=gradcheck epsilon=0.000001 max_abs_error=2.41e-10
analytic_dx=[...]
numeric_dx=[...]
analytic_dy=[...]
numeric_dy=[...]
```

## Library example

```rust
use gradient_lab::graph::Graph;
use gradient_lab::tensor::Tensor;

fn main() -> gradient_lab::Result<()> {
    let mut graph = Graph::new();
    let x = graph.leaf(Tensor::scalar(2.0));
    let y = graph.leaf(Tensor::scalar(3.0));
    let sum = graph.add(x, y)?;
    let square = graph.mul(sum, sum)?;
    graph.backward(square)?;
    assert_eq!(graph.grad(x).scalar_value()?, 10.0);
    Ok(())
}
```

See [`examples/linear_regression.rs`](examples/linear_regression.rs) for a complete
training example.

## Tests

```bash
cargo test
```

The test suite covers:

- every differentiable operation with central finite differences;
- shape mismatch, broadcast, and invalid-label errors;
- numerical stability of sigmoid and BCE at extreme logits;
- convergence of linear, logistic, and softmax regression on synthetic data;
- k-means cluster recovery and prediction consistency;
- model serialization round-trips and malformed-file rejection;
- deterministic RNG behavior.

No test result is claimed here: the tests were authored but not executed in the
authoring environment.

## Benchmarks

```bash
cargo run --release --bin bench
```

The benchmark binary uses only `std::time::Instant`. It performs warmup runs and reports
the median and p95 of repeated measurements as CSV:

```text
benchmark,dimension,median_ms,p95_ms,arch,os
matmul_f64,256,...
elementwise_add,16384,...
linear_train_steps,10,...
kmeans_iterations,5000,...
```

Methodology and caveats:

- timings are wall-clock and include allocation;
- results depend on CPU, compiler version, and power state;
- the harness reports medians, not best-case numbers;
- no numbers are checked in, because no benchmark has been run in this environment.

## Model format

Model files are text, versioned, and human-inspectable:

```text
gradient-lab model v1
kind linear
tensor w 4 1
1.0e0
...
tensor b 1 1
0.5e0
end
```

`save_model` and `load_model` validate the header, tensor names, ranks, dimensions, and
value counts. Parsing errors are reported instead of panicking.

## Limitations

- CPU-only, `f64`, single-threaded.
- No convolution, recurrent layers, attention, or GPU kernels.
- Full-batch training only; no minibatches or data loaders.
- No regularization, learning-rate schedules, or early stopping.
- k-means finds a local optimum and can be seed-sensitive.
- The graph stores intermediate tensors and is not optimized for large models.
- Not a replacement for a numerical linear algebra library; no LAPACK-style pivoting.

## Future work

- Broadcasting with a general `reduce_to_shape` backward rule.
- Minibatch iterators and CSV data loaders.
- L2 regularization and learning-rate schedules.
- A sparse tensor variant and a benchmark against a tuned BLAS.
- Serialization of optimizer state for resumable training.

## Project status

Initial implementation. Source, tests, documentation, and CI configuration were authored
without building or executing the project. The CI workflow compiles, lints, and tests on
push. Any numeric output shown above is illustrative.

## License

MIT. See [LICENSE](LICENSE).
