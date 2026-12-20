//! Deterministic RNG (xoshiro256++) plus seed-mixing helpers.
//!
//! Everything in the arena is reproducible: the simulator itself is a pure
//! function of actions, and every stochastic policy seeds a `Rng` from a
//! match seed, so evaluations can be replayed bit-for-bit.

/// SplitMix64 — used to expand a single u64 seed into 4 words of state.
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B2);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EBu64);
    z ^ (z >> 31)
}

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
    spare_normal: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut x = seed;
        let s = [
            splitmix64(&mut x),
            splitmix64(&mut x),
            splitmix64(&mut x),
            splitmix64(&mut x),
        ];
        Rng { s, spare_normal: None }
    }

    /// Mix several integers into one seed (league/eval reproducibility).
    pub fn mix_seed(parts: &[u64]) -> u64 {
        let mut h: u64 = 0x2545_F491_4F6C_DD1D;
        for p in parts {
            h ^= *p;
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 29;
        }
        h
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform f32 in [0,1).
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Uniform f32 in [lo,hi).
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }

    /// Standard normal via Box-Muller (cached second sample).
    pub fn normal(&mut self) -> f32 {
        if let Some(v) = self.spare_normal.take() {
            return v;
        }
        loop {
            let u1 = self.f32();
            let u2 = self.f32();
            if u1 <= 1e-7 {
                continue;
            }
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = core::f32::consts::TAU * u2;
            let (s, c) = theta.sin_cos();
            self.spare_normal = Some(r * s);
            return r * c;
        }
    }

    /// Uniform integer in [0,n). Modulo bias is below 2^-32 for n < 2^32 —
    /// negligible for every use in this project.
    pub fn below(&mut self, n: u32) -> u32 {
        debug_assert!(n > 0);
        (self.next_u64() % n as u64) as u32
    }

    pub fn bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }

    pub fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[self.below(v.len() as u32) as usize]
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below((i + 1) as u32) as usize;
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_across_instances() {
        let mut a = Rng::new(12345);
        let mut b = Rng::new(12345);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn uniform_bounds() {
        let mut r = Rng::new(7);
        for _ in 0..100_000 {
            let v = r.f32();
            assert!((0.0..1.0).contains(&v));
            let n = r.below(8);
            assert!(n < 8);
        }
    }

    #[test]
    fn normal_has_reasonable_spread() {
        let mut r = Rng::new(99);
        let mut mean = 0.0f32;
        let mut m2 = 0.0f32;
        let n = 20_000;
        for i in 1..=n {
            let x = r.normal();
            mean += x;
            m2 += x * x;
            let _ = i;
        }
        let mean = mean / n as f32;
        let var = m2 / n as f32 - mean * mean;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.1, "var {var}");
    }
}
