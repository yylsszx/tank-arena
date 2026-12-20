//! Single-layer LSTM with manual BPTT.
//!
//! Gate layout in the 4h-sized parameter blocks: [i, f, g, o], each block h.
//! Used by R2D2 (sequence replay + burn-in).

use tank_core::rng::Rng;

#[derive(Clone, Debug)]
pub struct LstmNet {
    pub in_dim: usize,
    pub hid: usize,
    /// [4h × in_dim] row-major
    pub w_ih: Vec<f32>,
    /// [4h × hid] row-major
    pub w_hh: Vec<f32>,
    /// [4h]
    pub b: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct LstmState {
    pub h: Vec<f32>,
    pub c: Vec<f32>,
}

impl LstmState {
    pub fn zeros(hid: usize) -> LstmState {
        LstmState {
            h: vec![0.0; hid],
            c: vec![0.0; hid],
        }
    }
    pub fn copy_from(&mut self, o: &LstmState) {
        self.h.copy_from_slice(&o.h);
        self.c.copy_from_slice(&o.c);
    }
}

/// Everything needed to backprop through one step.
#[derive(Clone, Debug)]
pub struct LstmStepCache {
    pub x: Vec<f32>,
    pub h_prev: Vec<f32>,
    pub c_prev: Vec<f32>,
    pub i_g: Vec<f32>,
    pub f_g: Vec<f32>,
    pub g_g: Vec<f32>,
    pub o_g: Vec<f32>,
    pub c: Vec<f32>,
    pub tanh_c: Vec<f32>,
    pub h: Vec<f32>,
}

impl LstmStepCache {
    pub fn zeros(in_dim: usize, hid: usize) -> LstmStepCache {
        LstmStepCache {
            x: vec![0.0; in_dim],
            h_prev: vec![0.0; hid],
            c_prev: vec![0.0; hid],
            i_g: vec![0.0; hid],
            f_g: vec![0.0; hid],
            g_g: vec![0.0; hid],
            o_g: vec![0.0; hid],
            c: vec![0.0; hid],
            tanh_c: vec![0.0; hid],
            h: vec![0.0; hid],
        }
    }
}

#[derive(Clone, Debug)]
pub struct LstmGrads {
    pub dw_ih: Vec<f32>,
    pub dw_hh: Vec<f32>,
    pub db: Vec<f32>,
}

impl LstmGrads {
    pub fn zeros(net: &LstmNet) -> LstmGrads {
        LstmGrads {
            dw_ih: vec![0.0; net.w_ih.len()],
            dw_hh: vec![0.0; net.w_hh.len()],
            db: vec![0.0; net.b.len()],
        }
    }
    pub fn zeros_like(&self) -> LstmGrads {
        LstmGrads {
            dw_ih: vec![0.0; self.dw_ih.len()],
            dw_hh: vec![0.0; self.dw_hh.len()],
            db: vec![0.0; self.db.len()],
        }
    }
}

#[inline]
fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

impl LstmNet {
    pub fn new(in_dim: usize, hid: usize, rng: &mut Rng) -> LstmNet {
        let bound = (6.0 / (in_dim + hid) as f32).sqrt() * 0.6;
        let mut mk = |n: usize, b: f32| -> Vec<f32> {
            (0..n).map(|_| rng.range(-b, b)).collect()
        };
        LstmNet {
            in_dim,
            hid,
            w_ih: mk(4 * hid * in_dim, bound),
            w_hh: mk(4 * hid * hid, bound * 0.7),
            b: {
                let mut b = vec![0.0f32; 4 * hid];
                // forget-gate bias starts positive (common stabilizer)
                for k in 0..hid {
                    b[hid + k] = 0.5;
                }
                b
            },
        }
    }

    /// One forward step; updates `st` and fills `cache`.
    pub fn step(&self, x: &[f32], st: &mut LstmState, cache: &mut LstmStepCache) {
        let h = self.hid;
        cache.x.copy_from_slice(x);
        cache.h_prev.copy_from_slice(&st.h);
        cache.c_prev.copy_from_slice(&st.c);
        // A = w_ih·x + w_hh·h_prev + b  → four h-sized blocks
        let mut a = vec![0.0f32; 4 * h];
        for o in 0..4 * h {
            let mut z = self.b[o];
            let row_ih = o * self.in_dim;
            for i in 0..self.in_dim {
                z += self.w_ih[row_ih + i] * x[i];
            }
            let row_hh = o * h;
            for j in 0..h {
                z += self.w_hh[row_hh + j] * st.h[j];
            }
            a[o] = z;
        }
        for k in 0..h {
            let i_g = sigmoid(a[k]);
            let f_g = sigmoid(a[h + k]);
            let g_g = a[2 * h + k].tanh();
            let o_g = sigmoid(a[3 * h + k]);
            let c = f_g * st.c[k] + i_g * g_g;
            let tc = c.tanh();
            let hh = o_g * tc;
            cache.i_g[k] = i_g;
            cache.f_g[k] = f_g;
            cache.g_g[k] = g_g;
            cache.o_g[k] = o_g;
            cache.c[k] = c;
            cache.tanh_c[k] = tc;
            cache.h[k] = hh;
            st.h[k] = hh;
            st.c[k] = c;
        }
    }

    /// Unroll a whole sequence (no grads). Returns the sequence of h outputs.
    pub fn unroll(&self, xs: &[Vec<f32>], st: &mut LstmState) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(xs.len());
        let mut cache = LstmStepCache::zeros(self.in_dim, self.hid);
        for x in xs {
            self.step(x, st, &mut cache);
            out.push(st.h.clone());
        }
        out
    }

    /// One BPTT step. `dh` = dL/dh_t (this step), `dc_in` = dL/dc_t arriving
    /// from step t+1 (pass zeros for the last step). Accumulates param grads.
    /// Returns (dx, dh_prev, dc_prev) to feed into step t−1.
    pub fn backward_step(
        &self,
        cache: &LstmStepCache,
        dh: &[f32],
        dc_in: &[f32],
        grads: &mut LstmGrads,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let h = self.hid;
        // dL/dc_t
        let mut dc = vec![0.0f32; h];
        for k in 0..h {
            dc[k] = dc_in[k] + dh[k] * cache.o_g[k] * (1.0 - cache.tanh_c[k] * cache.tanh_c[k]);
        }
        let mut dA = vec![0.0f32; 4 * h];
        let mut dh_prev = vec![0.0f32; h];
        let mut dc_prev = vec![0.0f32; h];
        for k in 0..h {
            let df = dc[k] * cache.c_prev[k];
            let di = dc[k] * cache.g_g[k];
            let dg = dc[k] * cache.i_g[k];
            let doo = dh[k] * cache.tanh_c[k];
            dA[k] = di * cache.i_g[k] * (1.0 - cache.i_g[k]);
            dA[h + k] = df * cache.f_g[k] * (1.0 - cache.f_g[k]);
            dA[2 * h + k] = dg * (1.0 - cache.g_g[k] * cache.g_g[k]);
            dA[3 * h + k] = doo * cache.o_g[k] * (1.0 - cache.o_g[k]);
            dc_prev[k] = dc[k] * cache.f_g[k];
        }
        // param grads
        for o in 0..4 * h {
            let da = dA[o];
            grads.db[o] += da;
            let row_ih = o * self.in_dim;
            for i in 0..self.in_dim {
                grads.dw_ih[row_ih + i] += da * cache.x[i];
            }
            let row_hh = o * h;
            for j in 0..h {
                grads.dw_hh[row_hh + j] += da * cache.h_prev[j];
                dh_prev[j] += self.w_hh[row_hh + j] * da;
            }
        }
        // dx
        let mut dx = vec![0.0f32; self.in_dim];
        for o in 0..4 * h {
            let da = dA[o];
            let row_ih = o * self.in_dim;
            for i in 0..self.in_dim {
                dx[i] += self.w_ih[row_ih + i] * da;
            }
        }
        (dx, dh_prev, dc_prev)
    }

    pub fn n_params(&self) -> usize {
        self.w_ih.len() + self.w_hh.len() + self.b.len()
    }

    pub fn params(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.n_params());
        v.extend_from_slice(&self.w_ih);
        v.extend_from_slice(&self.w_hh);
        v.extend_from_slice(&self.b);
        v
    }

    pub fn set_params(&mut self, flat: &[f32]) {
        let a = self.w_ih.len();
        let b = a + self.w_hh.len();
        self.w_ih.copy_from_slice(&flat[..a]);
        self.w_hh.copy_from_slice(&flat[a..b]);
        self.b.copy_from_slice(&flat[b..]);
    }

    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "in": self.in_dim,
            "hid": self.hid,
            "p": self.params(),
        })
    }

    pub fn from_json_value(v: &serde_json::Value) -> Option<LstmNet> {
        let in_dim = v.get("in")?.as_u64()? as usize;
        let hid = v.get("hid")?.as_u64()? as usize;
        let p = v.get("p")?.as_array()?;
        let p: Vec<f32> = p.iter().map(|x| x.as_f64().map(|f| f as f32)).collect::<Option<Vec<_>>>()?;
        let mut rng = Rng::new(1);
        let mut net = LstmNet::new(in_dim, hid, &mut rng);
        if net.n_params() != p.len() {
            return None;
        }
        net.set_params(&p);
        Some(net)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gradcheck::numerical_grad;
    use tank_core::rng::Rng;

    /// Loss = Σ_t w_t · h_t  (scalar) so grads are easy to hand-compute.
    #[test]
    fn lstm_bptt_matches_numerical() {
        let mut rng = Rng::new(31);
        let net = LstmNet::new(4, 5, &mut rng);
        let xs: Vec<Vec<f32>> = (0..3).map(|_| (0..4).map(|_| rng.range(-1.0, 1.0)).collect()).collect();
        let ws: Vec<Vec<f32>> = (0..3).map(|_| (0..5).map(|_| rng.range(-1.0, 1.0)).collect()).collect();
        let mut st = LstmState::zeros(5);
        let mut caches: Vec<LstmStepCache> = (0..3).map(|_| LstmStepCache::zeros(4, 5)).collect();
        for t in 0..3 {
            net.step(&xs[t], &mut st, &mut caches[t]);
        }
        let mut grads = LstmGrads::zeros(&net);
        // BPTT
        let mut dh = vec![0.0f32; 5];
        let mut dc = vec![0.0f32; 5];
        for t in (0..3).rev() {
            let dht: Vec<f32> = (0..5).map(|k| dh[k] + ws[t][k]).collect();
            let (_, dh_prev, dc_prev) = net.backward_step(&caches[t], &dht, &dc, &mut grads);
            dh = dh_prev;
            dc = dc_prev;
        }
        // numerical
        let flat = net.params();
        let f = |p: &[f32]| -> f32 {
            let mut n2 = net.clone();
            n2.set_params(p);
            let mut s = LstmState::zeros(5);
            let mut c = LstmStepCache::zeros(4, 5);
            let mut loss = 0.0f32;
            for t in 0..3 {
                n2.step(&xs[t], &mut s, &mut c);
                for k in 0..5 {
                    loss += ws[t][k] * s.h[k];
                }
            }
            loss
        };
        let num = numerical_grad(&f, &flat, 1e-3);
        let ana = {
            let mut a = Vec::new();
            a.extend(grads.dw_ih.iter().copied());
            a.extend(grads.dw_hh.iter().copied());
            a.extend(grads.db.iter().copied());
            a
        };
        for i in 0..flat.len() {
            assert!((ana[i] - num[i]).abs() < 6e-3, "param {i}: ana={} num={}", ana[i], num[i]);
        }
    }

    #[test]
    fn json_roundtrip() {
        let mut rng = Rng::new(77);
        let net = LstmNet::new(64, 64, &mut rng);
        let j = net.to_json_value();
        let net2 = LstmNet::from_json_value(&j).unwrap();
        assert_eq!(net.params(), net2.params());
    }
}
