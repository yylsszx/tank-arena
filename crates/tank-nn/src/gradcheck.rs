//! Numerical gradient checking (central differences).

pub fn numerical_grad(f: &dyn Fn(&[f32]) -> f32, x: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    let mut xp = x.to_vec();
    for i in 0..x.len() {
        let orig = xp[i];
        xp[i] = orig + eps;
        let fp = f(&xp);
        xp[i] = orig - eps;
        let fm = f(&xp);
        xp[i] = orig;
        out.push((fp - fm) / (2.0 * eps));
    }
    out
}

/// Max absolute deviation between two gradient vectors (with a relative
/// floor so tiny gradients don't fail spuriously).
pub fn max_dev(analytic: &[f32], numeric: &[f32]) -> f32 {
    let mut worst = 0.0f32;
    for i in 0..analytic.len().min(numeric.len()) {
        let a = analytic[i];
        let n = numeric[i];
        let scale = 1e-4 + a.abs().max(n.abs()) * 0.05;
        let err = (a - n).abs();
        let rel = err / scale;
        if rel > worst {
            worst = rel;
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numerical_grad_quadratic() {
        // f = x0² + 3·x1·x2 → grad = [2x0, 3x2, 3x1]
        // eps=1e-2: no truncation on a quadratic, and no cancellation noise.
        let f = |p: &[f32]| p[0] * p[0] + 3.0 * p[1] * p[2];
        let x = vec![2.0, 3.0, 5.0];
        let g = numerical_grad(&f, &x, 1e-2);
        // f32 central differences are accurate to ~4 significant digits here
        assert!((g[0] - 4.0).abs() < 2e-3);
        assert!((g[1] - 15.0).abs() < 2e-3);
        assert!((g[2] - 9.0).abs() < 2e-3);
    }
}
