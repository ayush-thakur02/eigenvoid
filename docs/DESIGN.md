# gradient-lab design notes

This document records the mathematics behind the implementation. It is intentionally
more precise than the README, because the point of the project is to show the derivations
rather than hide them behind a framework.

## 1. Tensors

A `Tensor` is a flat row-major `Vec<f64>` plus a shape `Vec<usize>`. The product of the
shape must equal the data length; `Tensor::new` enforces this and rejects overflow. An
empty shape denotes a scalar.

For a rank-2 tensor of shape `[rows, cols]`, element `(i, j)` is stored at `i * cols + j`.
`offset` validates every index before computing the flat position, so safe Rust cannot
index out of bounds through the public API.

The engine deliberately avoids general broadcasting. Two tensors must have identical
shapes for `add`, `sub`, `mul`, and `div`. Bias addition and scalar addition are separate
operations with explicit backward rules. This trades convenience for auditable gradients.

## 2. Reverse-mode tape

A `Graph` is an append-only vector of nodes:

```text
Node { value, grad, op, inputs }
```

Each operation receives node ids that already exist and appends a new node. Hence every
input id is smaller than the output id, and the vector is in topological order. For a root
node `r`, iterating `r, r-1, ..., 0` visits every node after all of its consumers.

Backpropagation:

1. Reset every `grad` to zero.
2. Seed `grad[root] = 1` in every element (this differentiates the sum of the root's
   outputs).
3. For each node in reverse order, dispatch on its operation and add the resulting
   adjoints into its input gradients.

If an operation is used more than once, gradients accumulate through `add_assign`, which
is the multivariate chain rule.

## 3. Adjoint rules

Let `g` be the incoming gradient of the output.

| Operation | Forward | Backward |
|-----------|---------|----------|
| `z = x + y` | elementwise | `dx = g`, `dy = g` |
| `z = x - y` | elementwise | `dx = g`, `dy = -g` |
| `z = x * y` | elementwise | `dx = g * y`, `dy = g * x` |
| `z = x / y` | elementwise | `dx = g / y`, `dy = -g * x / y^2` |
| `z = x + c` | scalar constant | `dx = g` |
| `z = c * x` | scalar constant | `dx = c * g` |
| `z = x + s` | `s` scalar node | `dx = g`, `ds = sum(g)` |
| `z = x + b` | row bias | `dx = g`, `db_j = sum_i g_ij` |
| `z = x @ y` | matrix product | `dx = g @ y^T`, `dy = x^T @ g` |
| `z = exp(x)` | elementwise | `dx = g * exp(x)` |
| `z = log(x)` | elementwise | `dx = g / x` |
| `z = relu(x)` | elementwise | `dx = g * [x > 0]` |
| `z = sigmoid(x)` | elementwise | `dx = g * z * (1 - z)` |
| `z = tanh(x)` | elementwise | `dx = g * (1 - z^2)` |
| `z = sum(x)` | scalar | `dx_i = g` |
| `z = mean(x)` | scalar | `dx_i = g / n` |

For `z = x @ y` with `x: [m, k]`, `y: [k, n]`, and `g: [m, n]`:

```text
dx[i, p] = sum_j g[i, j] * y[p, j]
dy[p, j] = sum_i x[i, p] * g[i, j]
```

The implementation uses dedicated loops for these two contractions. The left gradient
therefore has shape `[m, k]`; the right gradient has shape `[k, n]`.

## 4. Stable losses

### Binary cross-entropy from logits

For logit `x` and target `y` in `{0, 1}`:

```text
BCE(x, y) = max(x, 0) - x*y + log(1 + exp(-|x|))
```

This form avoids `log(0)` and overflowing `exp` for large positive or negative logits. The
mean loss over `N` elements has gradient:

```text
dL/dx = (sigmoid(x) - y) / N
```

### Softmax cross-entropy

For row logits `z` and class label `c`:

```text
logsumexp(z) = max(z) + log(sum_j exp(z_j - max(z)))
L_row = logsumexp(z) - z_c
```

The gradient with respect to the logits is `softmax(z) - onehot(c)`, averaged over rows.
Both the forward and backward implementations subtract the row maximum for stability.

## 5. Models

### Linear regression

```text
y_hat = Xw + b
L = mean((y_hat - y)^2)
```

### Logistic regression

```text
y_hat = sigmoid(Xw + b)
L = mean(BCE_with_logits(Xw + b, y))
```

### Softmax regression

```text
logits = XW + b
L = mean_rows(cross_entropy(logits, labels))
```

For each model the parameter tensors are graph leaves. The graph is rebuilt every epoch,
backpropagated, and then updated by the optimizer. This avoids keeping a stale computation
graph alive and makes optimizer state explicit.

## 6. Optimizers

### SGD with momentum

```text
v <- momentum * v + grad
param <- param - lr * v
```

### Adam

```text
m <- beta1 * m + (1 - beta1) * grad
v <- beta2 * v + (1 - beta2) * grad^2
m_hat <- m / (1 - beta1^t)
v_hat <- v / (1 - beta2^t)
param <- param - lr * m_hat / (sqrt(v_hat) + eps)
```

State is lazily initialized from the parameter shapes on the first step. Mismatched
parameter and gradient counts or shapes are errors rather than silent skips.

## 7. K-means

Initialization uses k-means++:

1. Choose the first centroid uniformly from the data.
2. For each remaining centroid, compute each point's squared distance to the nearest
   existing centroid, then sample a point with probability proportional to that distance.
3. Fall back to a uniform choice if all distances are zero.

Lloyd's iteration assigns each point to its nearest centroid, recomputes each centroid as
the mean of its assigned points, and stops when the total squared centroid movement falls
below `tolerance^2`. Empty clusters are re-seeded at the point with the largest distance to
its assigned centroid.

## 8. Numerics and scope

- All arithmetic is `f64`.
- No general broadcasting, strided views, or GPU kernels.
- Matrix multiplication uses a simple `i, p, j` loop suitable for small tensors.
- The graph retains every intermediate value until it is dropped.
- Tests compare analytic gradients to central finite differences with `epsilon = 1e-6`.

## 9. Serialization

The model format is a line-oriented text file with an explicit version header. Tensor
values are written with 17 significant digits (`{:.17e}`), which is enough to round-trip
IEEE-754 doubles exactly. The loader rejects duplicate tensor names, wrong value counts,
and unknown lines.

## 10. Planned extensions

- General broadcasting with reduction in the backward pass.
- Minibatch iterators and CSV ingestion.
- Optimizer state serialization and resume.
- Sparse matrices and a cache-blocked matmul benchmark.
