//! Fully-connected layer with manual forward/backward.

use tank_core::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Linear,
    Tanh,
    Relu,
}

impl Act {
    #[inline]
    fn apply(&self, z: f32) -> f32 {
        match self {
            Act::Linear => z,
            Act::Tanh => z.tanh(),
            Act::Relu => z.max(0.0),
        }
    }
    #[inline]
    fn deriv(&self, z: f32, a: f32) -> f32 {
        match self {
            Act::Linear => 1.0,
            Act::Tanh => 1.0 - a * a,
            Act::Relu => if z > 0.0 { 1.0 } else { 0.0 },
        }
    }
}

#[derive(Clone, Debug)]
pub struct Dense {
    pub in_dim: usize,
    pub out_dim: usize,
    /// row-major [out_dim × in_dim]
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub act: Act,
}

#[derive(Clone, Debug)]
pub struct DenseGrads {
    pub dw: Vec<f32>,
    pub db: Vec<f32>,
}

impl DenseGrads {
    pub fn zeros(d: &Dense) -> DenseGrads {
        DenseGrads {
            dw: vec![0.0; d.w.len()],
            db: vec![0.0; d.b.len()],
        }
    }
    pub fn zeros_like(&self) -> DenseGrads {
        DenseGrads {
            dw: vec![0.0; self.dw.len()],
            db: vec![0.0; self.db.len()],
        }
    }
}

impl Dense {
    /// Glorot/He uniform init.
    pub fn new(in_dim: usize, out_dim: usize, act: Act, rng: &mut Rng) -> Dense {
        let bound = match act {
            Act::Relu => (6.0 / in_dim as f32).sqrt(),
            _ => (6.0 / (in_dim + out_dim) as f32).sqrt(),
        };
        let mut w = Vec::with_capacity(in_dim * out_dim);
        for _ in 0..in_dim * out_dim {
            w.push(rng.range(-bound, bound));
        }
        Dense {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
            act,
        }
    }

    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let mut z = self.b[o];
            let row = o * self.in_dim;
            for i in 0..self.in_dim {
                z += self.w[row + i] * x[i];
            }
            out[o] = self.act.apply(z);
        }
    }

    /// dy is dL/d(activation). Returns dL/dx. Accumulates into grads.
    pub fn backward(&self, x: &[f32], dy: &[f32], grads: &mut DenseGrads) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(dy.len(), self.out_dim);
        let mut dz = vec![0.0f32; self.out_dim];
        for o in 0..self.out_dim {
            let row = o * self.in_dim;
            let mut z = self.b[o];
            for i in 0..self.in_dim {
                z += self.w[row + i] * x[i];
            }
            let a = self.act.apply(z);
            let d = self.act.deriv(z, a);
            dz[o] = dy[o] * d;
        }
        // accumulate grads
        for o in 0..self.out_dim {
            let row = o * self.in_dim;
            let dzo = dz[o];
            grads.db[o] += dzo;
            for i in 0..self.in_dim {
                grads.dw[row + i] += dzo * x[i];
            }
        }
        // dx
        let mut dx = vec![0.0f32; self.in_dim];
        for o in 0..self.out_dim {
            let row = o * self.in_dim;
            let dzo = dz[o];
            for i in 0..self.in_dim {
                dx[i] += self.w[row + i] * dzo;
            }
        }
        dx
    }

    pub fn n_params(&self) -> usize {
        self.w.len() + self.b.len()
    }

    pub fn params(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.n_params());
        v.extend_from_slice(&self.w);
        v.extend_from_slice(&self.b);
        v
    }

    pub fn set_params(&mut self, flat: &[f32]) {
        debug_assert_eq!(flat.len(), self.n_params());
        let nw = self.w.len();
        self.w.copy_from_slice(&flat[..nw]);
        self.b.copy_from_slice(&flat[nw..]);
    }

    /// Add Gaussian noise in-place (evolutionary mutation helper).
    pub fn perturb(&mut self, rng: &mut Rng, rate: f32, sigma: f32, reset_p: f32) {
        for v in &mut self.w {
            if rng.f32() < rate {
                if rng.f32() < reset_p {
                    *v = rng.normal() * 0.5;
                } else {
                    *v += rng.normal() * sigma;
                }
            }
        }
        for v in &mut self.b {
            if rng.f32() < rate {
                if rng.f32() < reset_p {
                    *v = rng.normal() * 0.3;
                } else {
                    *v += rng.normal() * sigma;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gradcheck::numerical_grad;

    #[test]
    fn dense_backward_matches_numerical() {
        let mut rng = Rng::new(11);
        let d = Dense::new(7, 5, Act::Tanh, &mut rng);
        let x: Vec<f32> = (0..7).map(|_| rng.range(-1.0, 1.0)).collect();
        let dy: Vec<f32> = (0..5).map(|_| rng.range(-1.0, 1.0)).collect();
        let mut g = DenseGrads::zeros(&d);
        let _dx = d.backward(&x, &dy, &mut g);
        let flat = d.params();
        let f = |p: &[f32]| {
            let mut d2 = d.clone();
            d2.set_params(p);
            let mut out = vec![0.0f32; 5];
            d2.forward(&x, &mut out);
            let mut loss = 0.0f32;
            for k in 0..5 {
                loss += out[k] * dy[k];
            }
            loss
        };
        let num = numerical_grad(&f, &flat, 1e-3);
        let mut worst = 0.0f32;
        for i in 0..flat.len() {
            let idx = if i < d.w.len() { i } else { i - d.w.len() };
            let ana = if i < d.w.len() { g.dw[idx] } else { g.db[idx] };
            let err = (ana - num[i]).abs();
            worst = worst.max(err);
            assert!(err < 5e-3, "param {i}: ana={ana} num={}", num[i]);
        }
        assert!(worst > 0.0);
    }

    #[test]
    fn dx_chain_consistent() {
        let mut rng = Rng::new(12);
        let d = Dense::new(4, 3, Act::Relu, &mut rng);
        // make all pre-activations positive so relu is active
        let x = vec![0.5, -0.2, 0.3, 0.1];
        let dy = vec![1.0, -1.0, 0.5];
        let mut g = DenseGrads::zeros(&d);
        let dx = d.backward(&x, &dy, &mut g);
        // numerical dx
        let eps = 1e-4;
        for i in 0..4 {
            let mut xp = x.clone();
            xp[i] += eps;
            let mut o1 = vec![0.0f32; 3];
            d.forward(&xp, &mut o1);
            let mut xm = x.clone();
            xm[i] -= eps;
            let mut o2 = vec![0.0f32; 3];
            d.forward(&xm, &mut o2);
            let num = (0..3).map(|k| (o1[k] - o2[k]) * dy[k] / (2.0 * eps)).sum::<f32>();
            assert!((num - dx[i]).abs() < 1e-3, "dx[{i}] ana={} num={}", dx[i], num);
        }
    }
}
