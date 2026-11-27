// SPDX-License-Identifier: MIT
//! Train linear regression on synthetic data.

use gradient_lab::models::{make_linear_data, LinearRegression};
use gradient_lab::optim::Sgd;
use gradient_lab::rng::Rng;

fn main() -> gradient_lab::Result<()> {
    let mut rng = Rng::seeded(42);
    let (x, y, true_weights) = make_linear_data(256, 4, 0.01, &mut rng);
    let mut model = LinearRegression::new(4, &mut rng);
    let mut optimizer = Sgd::new(0.05, 0.9)?;

    let losses = model.fit(&x, &y, 200, &mut optimizer)?;
    println!("first loss: {:.6}", losses.first().copied().unwrap_or(f64::NAN));
    println!("final loss: {:.6}", losses.last().copied().unwrap_or(f64::NAN));
    println!("learned weights: {:?}", model.w.data());
    println!("true weights:    {:?}", true_weights.data());
    Ok(())
}
