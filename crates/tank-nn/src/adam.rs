//! Adam optimizer with global-norm gradient clipping.

pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    m: Vec<f32>,
    v: Vec<f32>,
    t: u64,
}

impl Adam {
    pub fn new(n: usize, lr: f32) -> Adam {
        Adam {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    pub fn steps(&self) -> u64 {
        self.t
    }

    /// In-place Adam update on parallel param/grad slices.
    /// `grads` should already be clipped by the caller if desired.
    pub fn step(&mut self, params: &mut [f32], grads: &[f32]) {
        debug_assert_eq!(params.len(), grads.len());
        debug_assert_eq!(params.len(), self.m.len());
        self.t += 1;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            params[i] -= self.lr * mh / (vh.sqrt() + self.eps);
        }
    }

    /// Clip global L2 norm of `grads` to `max_norm`. Returns the pre-clip norm.
    pub fn clip_global_norm(grads: &mut [f32], max_norm: f32) -> f32 {
        let mut s = 0.0f32;
        for g in grads.iter() {
            s += g * g;
        }
        let n = s.sqrt();
        if n > max_norm && n > 1e-12 {
            let scale = max_norm / n;
            for g in grads.iter_mut() {
                *g *= scale;
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adam_minimizes_quadratic() {
        // minimize (x - 3)^2 + (y + 1)^2
        let mut p = vec![0.0f32, 0.0f32];
        let mut opt = Adam::new(2, 0.05);
        for _ in 0..800 {
            let g = vec![2.0 * (p[0] - 3.0), 2.0 * (p[1] + 1.0)];
            let mut g = g;
            Adam::clip_global_norm(&mut g, 10.0);
            opt.step(&mut p, &g);
        }
        assert!((p[0] - 3.0).abs() < 0.05, "{p:?}");
        assert!((p[1] + 1.0).abs() < 0.05, "{p:?}");
    }

    #[test]
    fn clip_norm_works() {
        let mut g = vec![3.0f32, 4.0];
        let n = Adam::clip_global_norm(&mut g, 1.0);
        assert!((n - 5.0).abs() < 1e-5);
        let m = (g[0] * g[0] + g[1] * g[1]).sqrt();
        assert!((m - 1.0).abs() < 1e-5);
        // no-op case
        let mut g2 = vec![0.01f32, 0.02];
        Adam::clip_global_norm(&mut g2, 10.0);
        assert!((g2[0] - 0.01).abs() < 1e-9);
    }
}
