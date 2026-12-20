//! Multi-layer perceptron: a chain of Dense layers with matched caches.

use crate::dense::{Act, Dense, DenseGrads};
use tank_core::rng::Rng;

#[derive(Clone, Debug)]
pub struct Mlp {
    pub layers: Vec<Dense>,
}

#[derive(Clone, Debug, Default)]
pub struct MlpCache {
    /// input of each layer (xs[0] = network input)
    pub xs: Vec<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct MlpGrads {
    pub layers: Vec<DenseGrads>,
}

impl MlpGrads {
    pub fn zeros(m: &Mlp) -> MlpGrads {
        MlpGrads {
            layers: m.layers.iter().map(DenseGrads::zeros).collect(),
        }
    }
    pub fn zeros_like(&self) -> MlpGrads {
        MlpGrads {
            layers: self.layers.iter().map(|g| g.zeros_like()).collect(),
        }
    }
}

impl Mlp {
    /// dims = [in, h1, ..., out], acts has len dims-1 (one per layer).
    pub fn new(dims: &[usize], acts: &[Act], rng: &mut Rng) -> Mlp {
        assert_eq!(dims.len() - 1, acts.len(), "dims/acts mismatch");
        let layers = dims
            .windows(2)
            .zip(acts.iter())
            .map(|(w, a)| Dense::new(w[0], w[1], *a, rng))
            .collect();
        Mlp { layers }
    }

    /// Forward; fills cache (inputs per layer). Returns output.
    pub fn forward(&self, x: &[f32], cache: &mut MlpCache) -> Vec<f32> {
        cache.xs.clear();
        cache.xs.push(x.to_vec());
        let mut cur = x.to_vec();
        for l in &self.layers {
            let mut out = vec![0.0f32; l.out_dim];
            l.forward(&cur, &mut out);
            cur = out;
            cache.xs.push(cur.clone());
        }
        cur
    }

    /// Forward without cache allocation (hot path for acting).
    pub fn forward_tmp(&self, x: &[f32], buf: &mut Vec<Vec<f32>>) -> Vec<f32> {
        buf.clear();
        buf.push(x.to_vec());
        let mut cur = x.to_vec();
        for l in &self.layers {
            let mut out = vec![0.0f32; l.out_dim];
            l.forward(&cur, &mut out);
            cur = out;
            buf.push(cur.clone());
        }
        cur
    }

    /// Backward from dL/d(out). Accumulates into grads.
    pub fn backward(&self, cache: &MlpCache, dout: &[f32], grads: &mut MlpGrads) {
        let mut dy = dout.to_vec();
        for li in (0..self.layers.len()).rev() {
            let l = &self.layers[li];
            let g = &mut grads.layers[li];
            let x = &cache.xs[li];
            let dx = l.backward(x, &dy, g);
            dy = dx;
        }
    }

    pub fn n_params(&self) -> usize {
        self.layers.iter().map(|l| l.n_params()).sum()
    }

    pub fn params(&self) -> Vec<f32> {
        let mut v = Vec::new();
        for l in &self.layers {
            v.extend(l.params());
        }
        v
    }

    pub fn set_params(&mut self, flat: &[f32]) {
        let mut off = 0;
        for l in &mut self.layers {
            let n = l.n_params();
            l.set_params(&flat[off..off + n]);
            off += n;
        }
    }

    /// Serialize to a compact JSON-friendly form.
    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "dims": self.dims(),
            "acts": self.layers.iter().map(|l| match l.act {
                Act::Linear => "linear",
                Act::Tanh => "tanh",
                Act::Relu => "relu",
            }).collect::<Vec<_>>(),
            "w": self.params(),
        })
    }

    pub fn from_json_value(v: &serde_json::Value) -> Option<Mlp> {
        let dims = v.get("dims")?.as_array()?;
        let dims: Vec<usize> = dims.iter().map(|x| x.as_u64().map(|u| u as usize)).collect::<Option<Vec<_>>>()?;
        let acts_s = v.get("acts")?.as_array()?;
        let acts: Vec<Act> = acts_s
            .iter()
            .map(|x| match x.as_str() {
                Some("linear") => Some(Act::Linear),
                Some("tanh") => Some(Act::Tanh),
                Some("relu") => Some(Act::Relu),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let w = v.get("w")?.as_array()?;
        let w: Vec<f32> = w.iter().map(|x| x.as_f64().map(|f| f as f32)).collect::<Option<Vec<_>>>()?;
        let mut rng = Rng::new(1);
        let mut m = Mlp::new(&dims, &acts, &mut rng);
        if m.n_params() != w.len() {
            return None;
        }
        m.set_params(&w);
        Some(m)
    }

    pub fn dims(&self) -> Vec<usize> {
        let mut d = Vec::with_capacity(self.layers.len() + 1);
        d.push(self.layers[0].in_dim);
        for l in &self.layers {
            d.push(l.out_dim);
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gradcheck::numerical_grad;
    use tank_core::rng::Rng;

    #[test]
    fn mlp_backward_matches_numerical() {
        let mut rng = Rng::new(21);
        let m = Mlp::new(&[6, 8, 3], &[Act::Tanh, Act::Linear], &mut rng);
        let x: Vec<f32> = (0..6).map(|_| rng.range(-1.0, 1.0)).collect();
        let wout: Vec<f32> = (0..3).map(|_| rng.range(-1.0, 1.0)).collect();
        let mut cache = MlpCache::default();
        let out = m.forward(&x, &mut cache);
        let mut grads = MlpGrads::zeros(&m);
        m.backward(&cache, &wout, &mut grads);
        // numerical
        let flat = m.params();
        let f = |p: &[f32]| {
            let mut m2 = m.clone();
            m2.set_params(p);
            let mut c = MlpCache::default();
            let o = m2.forward(&x, &mut c);
            (0..3).map(|k| o[k] * wout[k]).sum::<f32>()
        };
        let num = numerical_grad(&f, &flat, 1e-3);
        let ana = {
            let mut a = Vec::new();
            for g in &grads.layers {
                a.extend(g.dw.iter().copied());
                a.extend(g.db.iter().copied());
            }
            a
        };
        for i in 0..flat.len() {
            assert!((ana[i] - num[i]).abs() < 5e-3, "param {i}: ana={} num={}", ana[i], num[i]);
        }
    }

    #[test]
    fn json_roundtrip_exact() {
        let mut rng = Rng::new(5);
        let m = Mlp::new(&[93, 64, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let j = m.to_json_value();
        let m2 = Mlp::from_json_value(&j).unwrap();
        let a = m.params();
        let b = m2.params();
        for i in 0..a.len() {
            assert_eq!(a[i].to_bits(), b[i].to_bits(), "param {i} differs");
        }
    }
}
