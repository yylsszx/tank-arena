//! Per-tank behavior accumulators and the 10-dim behavior fingerprint.

use crate::config::{FP_DIM, GameConfig};

#[derive(Clone, Debug, Default)]
pub struct Accum {
    /// Steps while alive (denominator for most ratios).
    pub steps: u32,
    pub shots: u32,
    pub hits: u32,
    pub hits_taken: u32,
    pub kills: u32,
    pub fwd_steps: u32,
    pub back_steps: u32,
    pub hull_turn_steps: u32,
    pub turret_steps: u32,
    pub idle_steps: u32,
    pub dist_moved: f32,
    pub cover_steps: u32,
    pub no_los_steps: u32,
    pub flank_steps: u32,
    pub track_steps: u32,
    pub reload_keep_sum: f32,
    pub reload_keep_n: u32,
}

impl Accum {
    pub fn on_action(&mut self, a: u8) {
        use crate::config::*;
        match a {
            A_FWD => self.fwd_steps += 1,
            A_BACK => self.back_steps += 1,
            A_HULL_L | A_HULL_R => self.hull_turn_steps += 1,
            A_TUR_L | A_TUR_R => self.turret_steps += 1,
            A_FIRE => {}
            _ => self.idle_steps += 1,
        }
    }
}

/// Fingerprint layout (FP_DIM = 10), every value in [0,1]:
///  0 fire_per_step   shots / steps
///  1 hit_rate         hits / shots
///  2 move_norm        distance moved / (steps · move_fwd)
///  3 back_ratio       back steps / steps
///  4 idle_ratio       idle steps / steps
///  5 cover_ratio      steps within 6 units of an obstacle / steps
///  6 no_los_ratio     steps with no clear line to any living enemy / steps
///  7 flank_ratio      steps behind an enemy's hull arc (>100°) with LOS / steps
///  8 reload_keep      mean distance to nearest enemy while own reload>8 / 100
///  9 track_rate       steps with turret within 10° of a visible enemy / steps
pub fn fingerprint(acc: &Accum, cfg: &GameConfig) -> [f32; FP_DIM] {
    let n = acc.steps.max(1) as f32;
    let clamp01 = |v: f32| v.clamp(0.0, 1.0);
    let reload_keep = if acc.reload_keep_n > 0 {
        acc.reload_keep_sum / acc.reload_keep_n as f32 / 100.0
    } else {
        0.35 // neutral default when the tank never fired
    };
    [
        clamp01(acc.shots as f32 / n),
        clamp01(acc.hits as f32 / acc.shots.max(1) as f32),
        clamp01(acc.dist_moved / (n * cfg.move_fwd)),
        clamp01(acc.back_steps as f32 / n),
        clamp01(acc.idle_steps as f32 / n),
        clamp01(acc.cover_steps as f32 / n),
        clamp01(acc.no_los_steps as f32 / n),
        clamp01(acc.flank_steps as f32 / n),
        clamp01(reload_keep),
        clamp01(acc.track_steps as f32 / n),
    ]
}

pub const FP_LABELS: [&str; FP_DIM] = [
    "开火频率",
    "命中率",
    "移动强度",
    "倒车占比",
    "静止占比",
    "掩体停留",
    "无视线占比",
    "绕后占比",
    "装填期距离",
    "炮塔追踪",
];

pub const FP_LABELS_EN: [&str; FP_DIM] = [
    "fire rate",
    "hit rate",
    "movement",
    "backpedal",
    "idle",
    "cover stay",
    "no LOS",
    "flanking",
    "reload range",
    "turret tracking",
];

/// Cosine similarity of two fingerprints (all values non-negative).
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len().min(b.len()) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    (dot / (na * nb).sqrt()).clamp(0.0, 1.0)
}

/// Average several fingerprints.
pub fn mean_fps(items: &[[f32; FP_DIM]]) -> [f32; FP_DIM] {
    let mut out = [0.0f32; FP_DIM];
    if items.is_empty() {
        return out;
    }
    for it in items {
        for j in 0..FP_DIM {
            out[j] += it[j];
        }
    }
    for j in 0..FP_DIM {
        out[j] /= items.len() as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_identity_and_zero() {
        let a = [0.3, 0.5, 0.2, 0.1, 0.05, 0.4, 0.2, 0.05, 0.35, 0.6];
        assert!((cosine(&a, &a) - 1.0).abs() < 1e-6);
        let z = [0.0f32; FP_DIM];
        assert!(cosine(&a, &z) < 1e-6);
    }
}
