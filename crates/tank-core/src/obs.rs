//! Perception: the fixed-length observation vector (OBS_DIM = 93).
//! See `config.rs` for the documented layout.

use crate::config::*;
use crate::geom::{ray_circle, ray_rect, wrap_angle, V2};
use crate::sim::{MatchSim, TankState};

const DIAG: f32 = 141.4214; // sqrt(100² + 100²)

pub fn build(sim: &MatchSim, idx: usize) -> [f32; OBS_DIM] {
    let mut o = [0.0f32; OBS_DIM];
    let me: &TankState = &sim.tanks[idx];
    let cfg = &sim.cfg;

    // -- self block [0..9) --
    o[0] = me.hp / cfg.max_hp;
    o[1] = me.ammo as f32 / cfg.start_ammo as f32;
    o[2] = me.reload as f32 / cfg.reload_steps as f32;
    o[3] = me.x / cfg.world_w;
    o[4] = me.y / cfg.world_h;
    o[5] = me.hull.sin();
    o[6] = me.hull.cos();
    o[7] = (me.turret - me.hull).sin();
    o[8] = (me.turret - me.hull).cos();

    // -- enemies [9..15): two nearest alive, sorted by distance.
    //    Direction (sin, cos) is ALWAYS given; the DISTANCE slot is
    //    line-of-sight gated: 0 when a wall stands between (dist > 0
    //    ⇔ the enemy is visible). Hidden enemy hp/ammo/reload stay
    //    unobservable either way (POMDP for memory-based agents).
    let mut enemies: Vec<(f32, f32, bool)> = Vec::new(); // (true dist, bearing, los)
    for t in &sim.tanks {
        if t.team == me.team || !t.alive {
            continue;
        }
        let d = V2::dist(me.pos(), t.pos());
        let bearing = (t.y - me.y).atan2(t.x - me.x);
        let clear = !crate::geom::los_blocked(me.pos(), t.pos(), &sim.map.obstacles);
        enemies.push((d, bearing, clear));
    }
    enemies.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    for (k, e) in enemies.iter().take(2).enumerate() {
        let rel = wrap_angle(e.1 - me.hull);
        let base = 9 + k * 3;
        o[base] = rel.sin();
        o[base + 1] = rel.cos();
        o[base + 2] = if e.2 { (e.0 / DIAG).min(1.0) } else { 0.0 };
    }

    // -- ally [15..21) --
    for t in &sim.tanks {
        if t.team == me.team && t.slot != me.slot {
            // 2v2: exactly one such tank; 1v1: none
            if t.alive {
                let d = V2::dist(me.pos(), t.pos());
                let bearing = (t.y - me.y).atan2(t.x - me.x);
                let rel = wrap_angle(bearing - me.hull);
                o[15] = rel.sin();
                o[16] = rel.cos();
                o[17] = (d / DIAG).min(1.0);
                o[18] = t.hp / cfg.max_hp;
                o[19] = t.reload as f32 / cfg.reload_steps as f32;
                o[20] = 1.0;
            }
            break;
        }
    }

    // -- rays [21..93): 12 rays in hull frame, 30° apart --
    let step = core::f32::consts::TAU / cfg.ray_count as f32;
    for k in 0..cfg.ray_count {
        let ang = me.hull + step * k as f32;
        let d = V2::new(ang.cos(), ang.sin());
        let mut best_t = cfg.ray_range;
        let mut best_ty = 0usize; // none
        // walls (obstacles + arena bounds)
        for r in &sim.ray_blockers {
            if let Some(t) = ray_rect(me.pos(), d, r) {
                if t < best_t {
                    best_t = t;
                    best_ty = 1;
                }
            }
        }
        // other tanks
        for (j, t) in sim.tanks.iter().enumerate() {
            if j == idx || !t.alive {
                continue;
            }
            if let Some(ht) = ray_circle(me.pos(), d, t.pos(), cfg.tank_r) {
                if ht < best_t {
                    best_t = ht;
                    best_ty = if t.team == me.team { 3 } else { 2 };
                }
            }
        }
        // projectiles (any team — can't distinguish own trailing shot)
        for p in &sim.projs {
            if !p.alive {
                continue;
            }
            if let Some(ht) = ray_circle(me.pos(), d, V2::new(p.x, p.y), cfg.proj_r + 0.2) {
                if ht < best_t {
                    best_t = ht;
                    best_ty = 4;
                }
            }
        }
        let base = 21 + k * 5;
        let dist_norm = if best_ty == 0 {
            1.0
        } else {
            (best_t / cfg.ray_range).min(1.0)
        };
        o[base] = dist_norm;
        if best_ty > 0 {
            o[base + best_ty] = 1.0;
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_slots_are_onehot() {
        let s = crate::sim::MatchSim::new(
            crate::config::Mode::Duel1v1,
            0,
            GameConfig::default(),
        );
        let o = s.obs(0);
        for k in 0..12 {
            let b = 21 + k * 5;
            let sum: f32 = (1..5).map(|ty| o[b + ty]).sum();
            assert!(sum <= 1.0 + 1e-6, "ray {k} not one-hot: {sum}");
            assert!(o[b] >= 0.0 && o[b] <= 1.0);
        }
    }
}
