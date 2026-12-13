//! Resolution-adjusted logit-normal schedule from the pinned model reference.
//! The reference converts the evenly spaced intervals to f32 before evaluating
//! the inverse CDF in f64, then rounds each result to f32.
use std::io;
fn normal_quantile(p: f64) -> f64 {
    // Monotonic bisection of the normal CDF, once per step on CPU.
    let (mut lo, mut hi) = (-12.0, 12.0);
    for _ in 0..64 {
        let mid = (lo + hi) * 0.5;
        let cdf = 0.5 * libm::erfc(-mid / std::f64::consts::SQRT_2);
        if cdf < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}
pub fn timesteps(width: usize, height: usize, steps: usize) -> io::Result<Vec<[f32; 2]>> {
    if width == 0 || height == 0 || steps == 0 || steps > 10000 {
        return Err(io::Error::other("invalid schedule dimensions/steps"));
    }
    let mean = 1.25 + 0.25 * ((width as f64 * height as f64) / (512.0 * 512.0)).ln();
    let min = 1.0 / (1.0 + 9.0f64.exp());
    let max = 1.0 / (1.0 + (-7.5f64).exp());
    let values: Vec<f32> = (0..=steps)
        .map(|i| {
            let p = (i as f64 / steps as f64) as f32 as f64;
            let y = if i == 0 {
                1.0
            } else if i == steps {
                0.0
            } else {
                1.0 - 1.0 / (1.0 + (-(mean + 2.25 * normal_quantile(p))).exp())
            };
            y.clamp(min, max) as f32
        })
        .collect();
    Ok((1..=steps)
        .rev()
        .map(|i| [values[i], values[i - 1]])
        .collect())
}
