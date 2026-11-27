// SPDX-License-Identifier: MIT
//! Lloyd's algorithm with k-means++ seeding.
//!
//! The implementation is intentionally small: points are dense `f64` rows,
//! assignments are recomputed from scratch each iteration, and empty clusters
//! are repaired by moving their centroid to the worst-fit point.

use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::{Error, Result};

/// K-means model and its most recent optimization trace.
#[derive(Clone, Debug)]
pub struct KMeans {
    pub k: usize,
    pub max_iters: usize,
    pub tolerance: f64,
    pub centroids: Option<Tensor>,
    pub inertia: f64,
    pub history: Vec<f64>,
}

impl KMeans {
    pub fn new(k: usize, max_iters: usize, tolerance: f64) -> Result<Self> {
        if k == 0 {
            return Err(Error::input("k must be positive"));
        }
        if max_iters == 0 {
            return Err(Error::input("max_iters must be positive"));
        }
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(Error::input("tolerance must be positive and finite"));
        }
        Ok(Self {
            k,
            max_iters,
            tolerance,
            centroids: None,
            inertia: f64::INFINITY,
            history: Vec::new(),
        })
    }

    /// Fits the model and returns the final cluster assignment per point.
    pub fn fit(&mut self, x: &Tensor, rng: &mut Rng) -> Result<Vec<usize>> {
        self.validate_features(x)?;
        let points = x.shape()[0];
        if points < self.k {
            return Err(Error::input(format!(
                "cannot fit {} clusters to {} points",
                self.k, points
            )));
        }
        let dims = x.shape()[1];
        self.history.clear();

        let mut centroids = self.seed_centroids(x, rng);
        let mut assignments = vec![0usize; points];
        self.inertia = f64::INFINITY;

        for _ in 0..self.max_iters {
            let inertia = self.assign_points(x, &centroids, &mut assignments);
            let previous_centroids = centroids.clone();
            let mut counts = vec![0usize; self.k];
            let mut sums = vec![0.0f64; self.k * dims];
            for (point, &cluster) in assignments.iter().enumerate() {
                counts[cluster] += 1;
                for axis in 0..dims {
                    sums[cluster * dims + axis] += x.data()[point * dims + axis];
                }
            }
            for cluster in 0..self.k {
                if counts[cluster] == 0 {
                    let replacement = self.worst_fit_point(x, &centroids, &assignments);
                    for axis in 0..dims {
                        centroids.data_mut()[cluster * dims + axis] =
                            x.data()[replacement * dims + axis];
                    }
                } else {
                    for axis in 0..dims {
                        centroids.data_mut()[cluster * dims + axis] =
                            sums[cluster * dims + axis] / counts[cluster] as f64;
                    }
                }
            }
            self.history.push(inertia);
            self.inertia = inertia;

            let mut shift = 0.0;
            for element in 0..centroids.numel() {
                let difference = centroids.data()[element] - previous_centroids.data()[element];
                shift += difference * difference;
            }
            self.centroids = Some(centroids.clone());
            if shift <= self.tolerance * self.tolerance {
                break;
            }
        }

        // Recompute the final assignment and inertia against the final centers.
        self.inertia = self.assign_points(x, &centroids, &mut assignments);
        self.centroids = Some(centroids);
        Ok(assignments)
    }

    /// Assigns points to the nearest learned centroid.
    pub fn predict(&self, x: &Tensor) -> Result<Vec<usize>> {
        let centroids = self
            .centroids
            .as_ref()
            .ok_or_else(|| Error::input("model has not been fitted"))?;
        self.validate_features(x)?;
        if x.shape()[1] != centroids.shape()[1] {
            return Err(Error::shape("feature dimensions do not match centroids"));
        }
        let mut assignments = vec![0usize; x.shape()[0]];
        self.assign_points(x, centroids, &mut assignments);
        Ok(assignments)
    }

    fn validate_features(&self, x: &Tensor) -> Result<()> {
        if x.rank() != 2 {
            return Err(Error::shape(format!(
                "features must be rank 2, received {:?}",
                x.shape()
            )));
        }
        if x.shape()[0] == 0 || x.shape()[1] == 0 {
            return Err(Error::input("feature matrix must not be empty"));
        }
        Ok(())
    }

    fn seed_centroids(&self, x: &Tensor, rng: &mut Rng) -> Tensor {
        let points = x.shape()[0];
        let dims = x.shape()[1];
        let mut centroids = Tensor::zeros(vec![self.k, dims]).expect("valid centroid shape");
        let first = rng.gen_range(0, points);
        for axis in 0..dims {
            centroids.data_mut()[axis] = x.data()[first * dims + axis];
        }
        let mut distances = vec![f64::INFINITY; points];
        for cluster in 1..self.k {
            for (point, distance) in distances.iter_mut().enumerate() {
                let mut best = f64::INFINITY;
                for previous in 0..cluster {
                    let candidate = squared_distance(
                        &x.data()[point * dims..point * dims + dims],
                        &centroids.data()[previous * dims..previous * dims + dims],
                    );
                    best = best.min(candidate);
                }
                *distance = best;
            }
            let total: f64 = distances.iter().sum();
            let chosen = if total.is_finite() && total > 0.0 {
                let threshold = rng.next_f64() * total;
                let mut cumulative = 0.0;
                let mut selected = points - 1;
                for (point, &distance) in distances.iter().enumerate() {
                    cumulative += distance;
                    if cumulative >= threshold {
                        selected = point;
                        break;
                    }
                }
                selected
            } else {
                rng.gen_range(0, points)
            };
            for axis in 0..dims {
                centroids.data_mut()[cluster * dims + axis] =
                    x.data()[chosen * dims + axis];
            }
        }
        centroids
    }

    fn assign_points(&self, x: &Tensor, centroids: &Tensor, assignments: &mut [usize]) -> f64 {
        let points = x.shape()[0];
        let dims = x.shape()[1];
        let mut inertia = 0.0;
        for point in 0..points {
            let mut best_cluster = 0usize;
            let mut best_distance = f64::INFINITY;
            for cluster in 0..self.k {
                let distance = squared_distance(
                    &x.data()[point * dims..point * dims + dims],
                    &centroids.data()[cluster * dims..cluster * dims + dims],
                );
                if distance < best_distance {
                    best_distance = distance;
                    best_cluster = cluster;
                }
            }
            assignments[point] = best_cluster;
            inertia += best_distance;
        }
        inertia
    }

    fn worst_fit_point(&self, x: &Tensor, centroids: &Tensor, assignments: &[usize]) -> usize {
        let dims = x.shape()[1];
        let mut worst_point = 0usize;
        let mut worst_distance = f64::NEG_INFINITY;
        for (point, &cluster) in assignments.iter().enumerate() {
            let distance = squared_distance(
                &x.data()[point * dims..point * dims + dims],
                &centroids.data()[cluster * dims..cluster * dims + dims],
            );
            if distance > worst_distance {
                worst_distance = distance;
                worst_point = point;
            }
        }
        worst_point
    }
}

fn squared_distance(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::make_blobs;

    #[test]
    fn recovers_separated_blobs() {
        let mut rng = Rng::seeded(11);
        let centers = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]];
        let mut features = Vec::new();
        let mut labels = Vec::new();
        for (cluster, center) in centers.iter().enumerate() {
            for _ in 0..40 {
                features.push(center[0] + 0.3 * rng.normal());
                features.push(center[1] + 0.3 * rng.normal());
                labels.push(cluster);
            }
        }
        let x = Tensor::new(features, vec![120, 2]).unwrap();
        let mut model = KMeans::new(3, 50, 1e-6).unwrap();
        let assignments = model.fit(&x, &mut rng).unwrap();
        assert_eq!(assignments.len(), 120);
        assert_eq!(model.centroids.as_ref().unwrap().shape(), &[3, 2]);
        assert!(model.inertia.is_finite());

        // Points from the same generated blob must land in the same cluster.
        for (index, &label) in labels.iter().enumerate() {
            for (other, &other_label) in labels.iter().enumerate() {
                if label == other_label {
                    assert_eq!(assignments[index], assignments[other]);
                }
            }
        }
    }

    #[test]
    fn predict_matches_fit_assignments() {
        let mut rng = Rng::seeded(5);
        let (x, _, _) = make_blobs(60, 2, 0.2, &mut rng);
        let mut model = KMeans::new(2, 30, 1e-9).unwrap();
        let assignments = model.fit(&x, &mut rng).unwrap();
        assert_eq!(model.predict(&x).unwrap(), assignments);
    }

    #[test]
    fn rejects_too_many_clusters() {
        let mut rng = Rng::seeded(1);
        let (x, _, _) = make_blobs(2, 2, 0.1, &mut rng);
        let mut model = KMeans::new(3, 10, 1e-6).unwrap();
        assert!(model.fit(&x, &mut rng).is_err());
    }
}
