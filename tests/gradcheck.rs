// SPDX-License-Identifier: MIT
//! Finite-difference gradient checks for every differentiable operation.

use gradient_lab::graph::Graph;
use gradient_lab::tensor::Tensor;

fn evaluate<F>(values: &[Tensor], build: &F) -> (f64, Vec<Tensor>)
where
    F: Fn(&mut Graph, &[usize]) -> usize,
{
    let mut graph = Graph::new();
    let ids: Vec<usize> = values
        .iter()
        .cloned()
        .map(|value| graph.leaf(value))
        .collect();
    let root = build(&mut graph, &ids);
    graph.backward(root).unwrap();
    let loss = graph.value(root).sum_all();
    let grads = ids
        .iter()
        .map(|&id| graph.grad(id).clone())
        .collect::<Vec<_>>();
    (loss, grads)
}

fn check<F>(name: &str, values: &[Tensor], build: F, tolerance: f64)
where
    F: Fn(&mut Graph, &[usize]) -> usize,
{
    let (_, analytic) = evaluate(values, &build);
    let epsilon = 1e-6;
    for (input_index, value) in values.iter().enumerate() {
        for element in 0..value.numel() {
            let original = value.data()[element];

            let mut plus_values = values.to_vec();
            plus_values[input_index].data_mut()[element] = original + epsilon;
            let (plus_loss, _) = evaluate(&plus_values, &build);

            let mut minus_values = values.to_vec();
            minus_values[input_index].data_mut()[element] = original - epsilon;
            let (minus_loss, _) = evaluate(&minus_values, &build);

            let numeric = (plus_loss - minus_loss) / (2.0 * epsilon);
            let analytic_value = analytic[input_index].data()[element];
            assert!(
                (numeric - analytic_value).abs() <= tolerance * (1.0 + numeric.abs()),
                "{name}: input {input_index} element {element}: numeric={numeric}, analytic={analytic_value}"
            );
        }
    }
}

fn fixed(rows: usize, cols: usize, seed: f64) -> Tensor {
    let mut data = Vec::with_capacity(rows * cols);
    for index in 0..rows * cols {
        data.push(((index as f64 + 1.0) * seed).sin() + 0.1);
    }
    Tensor::new(data, vec![rows, cols]).unwrap()
}

#[test]
fn add_and_sub_gradients() {
    let a = fixed(2, 3, 1.0);
    let b = fixed(2, 3, 2.0);
    check("add", &[a.clone(), b.clone()], |graph, ids| {
        graph.add(ids[0], ids[1]).unwrap()
    }, 1e-6);
    check("sub", &[a, b], |graph, ids| {
        graph.sub(ids[0], ids[1]).unwrap()
    }, 1e-6);
}

#[test]
fn mul_and_div_gradients() {
    let a = Tensor::new(vec![1.5, -0.7, 2.2], vec![3]).unwrap();
    let b = Tensor::new(vec![2.0, 3.5, -1.25], vec![3]).unwrap();
    check("mul", &[a.clone(), b.clone()], |graph, ids| {
        graph.mul(ids[0], ids[1]).unwrap()
    }, 1e-6);
    check("div", &[a, b], |graph, ids| {
        graph.div(ids[0], ids[1]).unwrap()
    }, 1e-6);
}

#[test]
fn matmul_gradients() {
    let a = fixed(2, 3, 0.7);
    let b = fixed(3, 2, 1.3);
    check("matmul", &[a, b], |graph, ids| {
        graph.matmul(ids[0], ids[1]).unwrap()
    }, 1e-5);
}

#[test]
fn scalar_and_bias_gradients() {
    let x = fixed(2, 3, 0.4);
    let bias = Tensor::new(vec![0.2, -0.3, 0.7], vec![3]).unwrap();
    let scalar = Tensor::new(vec![0.5], vec![1]).unwrap();
    check("add_bias", &[x.clone(), bias], |graph, ids| {
        graph.add_bias(ids[0], ids[1]).unwrap()
    }, 1e-6);
    check("add_scalar_node", &[x, scalar], |graph, ids| {
        graph.add_scalar_node(ids[0], ids[1]).unwrap()
    }, 1e-6);
}

#[test]
fn unary_gradients() {
    let positive = Tensor::new(vec![0.3, 1.2, 2.5], vec![3]).unwrap();
    let signed = Tensor::new(vec![-0.8, 0.4, 1.7], vec![3]).unwrap();

    check("exp", std::slice::from_ref(&signed), |graph, ids| {
        graph.exp(ids[0])
    }, 1e-6);
    check("log", std::slice::from_ref(&positive), |graph, ids| {
        graph.log(ids[0])
    }, 1e-6);
    check("relu", std::slice::from_ref(&signed), |graph, ids| {
        graph.relu(ids[0])
    }, 1e-6);
    check("sigmoid", std::slice::from_ref(&signed), |graph, ids| {
        graph.sigmoid(ids[0])
    }, 1e-6);
    check("tanh", std::slice::from_ref(&signed), |graph, ids| {
        graph.tanh(ids[0])
    }, 1e-6);
}

#[test]
fn reduction_gradients() {
    let values = fixed(3, 4, 0.9);
    check("sum_all", std::slice::from_ref(&values), |graph, ids| {
        graph.sum_all(ids[0])
    }, 1e-6);
    check("mean_all", std::slice::from_ref(&values), |graph, ids| {
        graph.mean_all(ids[0])
    }, 1e-6);
}

#[test]
fn bce_gradient() {
    let logits = Tensor::new(vec![0.3, -1.2, 2.0, 0.0], vec![4]).unwrap();
    let targets = Tensor::new(vec![1.0, 0.0, 1.0, 0.0], vec![4]).unwrap();
    let captured = targets.clone();
    check("bce", std::slice::from_ref(&logits), move |graph, ids| {
        graph.bce_with_logits(ids[0], &captured).unwrap()
    }, 1e-6);
}

#[test]
fn cross_entropy_gradient() {
    let logits = fixed(3, 4, 0.6);
    let labels = vec![0usize, 2, 3];
    check("cross_entropy", std::slice::from_ref(&logits), move |graph, ids| {
        graph.cross_entropy(ids[0], &labels).unwrap()
    }, 1e-5);
}

#[test]
fn invalid_shapes_are_rejected() {
    let mut graph = Graph::new();
    let a = graph.leaf(Tensor::new(vec![1.0, 2.0], vec![2]).unwrap());
    let b = graph.leaf(Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap());
    assert!(graph.add(a, b).is_err());
    assert!(graph.matmul(a, b).is_err());

    let logits = graph.leaf(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    assert!(graph.cross_entropy(logits, &[2]).is_err());
    assert!(graph.cross_entropy(logits, &[0, 1]).is_err());
}

#[test]
fn bce_rejects_shape_mismatch() {
    let mut graph = Graph::new();
    let logits = graph.leaf(Tensor::new(vec![0.1, 0.2], vec![2]).unwrap());
    let targets = Tensor::new(vec![1.0], vec![1]).unwrap();
    assert!(graph.bce_with_logits(logits, &targets).is_err());
}
