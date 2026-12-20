//! The environment-facing policy interface, shared by every algorithm.

use crate::config::OBS_DIM;

pub trait Policy {
    /// Produce one action given the observation (length OBS_DIM).
    /// `stochastic=false` → deterministic/argmax mode (evaluation);
    /// `stochastic=true` → sampling mode (training rollouts / exploration).
    fn act(&mut self, obs: &[f32], stochastic: bool) -> u8;

    /// Called once at episode start. Use the seed for any internal RNG so
    /// evaluations are reproducible; reset recurrent state here.
    fn reset(&mut self, _seed: u64) {}

    fn kind(&self) -> &'static str {
        "policy"
    }
}

/// A policy that does nothing (placeholder / baseline).
pub struct IdlePolicy;
impl Policy for IdlePolicy {
    fn act(&mut self, _obs: &[f32], _stochastic: bool) -> u8 {
        crate::config::A_IDLE
    }
    fn kind(&self) -> &'static str {
        "idle"
    }
}

/// Uniform random policy; seeded per episode via `reset`.
pub struct RandomPolicy {
    pub rng: crate::rng::Rng,
}
impl RandomPolicy {
    pub fn new() -> RandomPolicy {
        RandomPolicy { rng: crate::rng::Rng::new(0) }
    }
}
impl Default for RandomPolicy {
    fn default() -> Self {
        Self::new()
    }
}
impl Policy for RandomPolicy {
    fn act(&mut self, _obs: &[f32], _stochastic: bool) -> u8 {
        self.rng.below(crate::config::ACTIONS as u32) as u8
    }
    fn reset(&mut self, seed: u64) {
        self.rng = crate::rng::Rng::new(seed);
    }
    fn kind(&self) -> &'static str {
        "random"
    }
}

/// Helper: sample an action index from 8 logits with temperature, or argmax.
pub fn act_from_logits(logits: &[f32; 8], stochastic: bool, temperature: f32, rng: &mut crate::rng::Rng) -> u8 {
    if !stochastic {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, l) in logits.iter().enumerate() {
            if *l > bv {
                bv = *l;
                best = i;
            }
        }
        return best as u8;
    }
    // softmax sample
    let t = temperature.max(1e-3);
    let mut maxv = f32::NEG_INFINITY;
    for l in logits {
        if *l > maxv {
            maxv = *l;
        }
    }
    let mut probs = [0.0f32; 8];
    let mut sum = 0.0;
    for i in 0..8 {
        let e = ((logits[i] - maxv) / t).exp();
        probs[i] = e;
        sum += e;
    }
    let mut r = rng.f32() * sum;
    for i in 0..8 {
        r -= probs[i];
        if r <= 0.0 {
            return i as u8;
        }
    }
    7
}

/// Softmax probabilities from logits (for entropy/logp computations).
pub fn softmax8(logits: &[f32; 8], temperature: f32) -> [f32; 8] {
    let t = temperature.max(1e-3);
    let mut maxv = f32::NEG_INFINITY;
    for l in logits {
        if *l > maxv {
            maxv = *l;
        }
    }
    let mut out = [0.0f32; 8];
    let mut sum = 0.0;
    for i in 0..8 {
        let e = ((logits[i] - maxv) / t).exp();
        out[i] = e;
        sum += e;
    }
    for o in &mut out {
        *o /= sum.max(1e-12);
    }
    out
}

pub const OBS: usize = OBS_DIM;
