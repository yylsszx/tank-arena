//! C51 distributional Q-learning support: atoms, projection, expectations.

#[derive(Clone, Debug)]
pub struct C51 {
    pub n_atoms: usize,
    pub vmin: f32,
    pub vmax: f32,
    /// z_j support (computed)
    pub support: Vec<f32>,
}

impl C51 {
    pub fn new(n_atoms: usize, vmin: f32, vmax: f32) -> C51 {
        let support = (0..n_atoms)
            .map(|j| vmin + (vmax - vmin) * j as f32 / (n_atoms - 1) as f32)
            .collect();
        C51 {
            n_atoms,
            vmin,
            vmax,
            support,
        }
    }

    pub fn delta(&self) -> f32 {
        (self.vmax - self.vmin) / (self.n_atoms - 1) as f32
    }

    /// E[Q] under a distribution.
    pub fn q_value(&self, probs: &[f32]) -> f32 {
        let mut s = 0.0f32;
        for j in 0..self.n_atoms {
            s += self.support[j] * probs[j];
        }
        s
    }

    /// Project the bootstrap distribution `next_probs` (already selected for
    /// the bootstrap action) shifted by (r, γ) onto the support.
    /// If `done`, the target is a point mass at r.
    pub fn project(&self, r: f32, gamma: f32, done: bool, next_probs: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_atoms];
        let delta = self.delta();
        if done {
            let b = ((r - self.vmin) / delta).clamp(0.0, (self.n_atoms - 1) as f32);
            let l = b.floor() as usize;
            let u = b.ceil() as usize;
            let frac = b - l as f32;
            if l == u {
                out[l] += 1.0;
            } else {
                out[l] += 1.0 - frac;
                out[u] += frac;
            }
            return out;
        }
        for j in 0..self.n_atoms {
            let t = r + gamma * self.support[j];
            let b = ((t - self.vmin) / delta).clamp(0.0, (self.n_atoms - 1) as f32);
            let l = b.floor() as usize;
            let u = b.ceil() as usize;
            let pj = next_probs[j];
            if l == u {
                out[l] += pj;
            } else {
                let lo_w = (u as f32 - b) * pj;
                let hi_w = (b - l as f32) * pj;
                out[l] += lo_w;
                out[u] += hi_w;
            }
        }
        out
    }

    /// Cross-entropy gradient wrt logits given target distribution:
    /// dL/dlogit_k = p_k − t_k (softmax + CE).
    pub fn ce_grad(&self, logits: &[f32], target: &[f32]) -> Vec<f32> {
        // softmax
        let mut maxv = f32::NEG_INFINITY;
        for l in logits {
            if *l > maxv {
                maxv = *l;
            }
        }
        let mut p = vec![0.0f32; self.n_atoms];
        let mut sum = 0.0f32;
        for k in 0..self.n_atoms {
            let e = (logits[k] - maxv).exp();
            p[k] = e;
            sum += e;
        }
        for k in 0..self.n_atoms {
            p[k] /= sum.max(1e-12);
        }
        let mut g = vec![0.0f32; self.n_atoms];
        for k in 0..self.n_atoms {
            g[k] = p[k] - target[k];
        }
        g
    }

    pub fn softmax(&self, logits: &[f32]) -> Vec<f32> {
        let mut maxv = f32::NEG_INFINITY;
        for l in logits {
            if *l > maxv {
                maxv = *l;
            }
        }
        let mut p = vec![0.0f32; self.n_atoms];
        let mut sum = 0.0f32;
        for k in 0..self.n_atoms {
            let e = (logits[k] - maxv).exp();
            p[k] = e;
            sum += e;
        }
        for v in &mut p {
            *v /= sum.max(1e-12);
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_conserves_mass() {
        let c51 = C51::new(51, -150.0, 150.0);
        let next: Vec<f32> = (0..51).map(|j| if j == 25 { 1.0 } else { 0.0 }).collect();
        let out = c51.project(10.0, 0.99, false, &next);
        let mass: f32 = out.iter().sum();
        assert!((mass - 1.0).abs() < 1e-5, "mass={mass}");
        for v in &out {
            assert!(*v >= -1e-6);
        }
    }

    #[test]
    fn projection_point_mass_done() {
        let c51 = C51::new(51, -150.0, 150.0);
        let out = c51.project(50.0, 0.99, true, &[]);
        let mass: f32 = out.iter().sum();
        assert!((mass - 1.0).abs() < 1e-6);
        // r=50 maps between atoms 65 and 66? vmin=-150, delta=6 → b=(200)/6=33.33
        let b: f32 = (50.0 + 150.0) / 6.0;
        let l = b.floor() as usize;
        let frac = b - l as f32;
        assert!((out[l] - (1.0 - frac)).abs() < 1e-5);
        assert!((out[l + 1] - frac).abs() < 1e-5);
    }

    #[test]
    fn q_expectation() {
        let c51 = C51::new(51, -150.0, 150.0);
        let mut probs = vec![0.0f32; 51];
        probs[10] = 0.5;
        probs[40] = 0.5;
        let q = c51.q_value(&probs);
        let expect = 0.5 * (c51.support[10] + c51.support[40]);
        assert!((q - expect).abs() < 1e-4);
    }

    #[test]
    fn ce_grad_zero_at_optimum() {
        let c51 = C51::new(51, -150.0, 150.0);
        let mut t = vec![0.0f32; 51];
        t[7] = 1.0;
        // logits that softmax to t: large value at 7
        let logits: Vec<f32> = (0..51).map(|j| if j == 7 { 20.0 } else { 0.0 }).collect();
        let g = c51.ce_grad(&logits, &t);
        for v in &g {
            assert!(v.abs() < 1e-4, "{v}");
        }
    }
}
