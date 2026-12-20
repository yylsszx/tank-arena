//! Hand-crafted rule-based script policy — the fixed benchmark every
//! algorithm must beat (PPO target: >90% win rate vs this).
//!
//! Perception contract it relies on:
//!  * enemy slots give (sin, cos) of the bearing ALWAYS, and the DISTANCE
//!    only when line-of-sight is clear (dist > 0 ⟺ visible);
//!  * ray k=0 is dead ahead (wall distance).

use tank_core::config::*;
use tank_core::geom::wrap_angle;
use tank_core::policy::Policy;
use tank_core::rng::Rng;

/// Deterministic tactical script: rush to range while sliding along walls,
/// aim the turret, fire on a tight lateral cone, kite when crowded.
pub struct ScriptPolicy {
    rng: Rng,
    /// position-stuck counter for the rush phase (head-on wall deadlock)
    stuck: u16,
    last_x: f32,
    last_y: f32,
}

impl Default for ScriptPolicy {
    fn default() -> Self {
        ScriptPolicy { rng: Rng::new(0), stuck: 0, last_x: -1.0, last_y: -1.0 }
    }
}

impl ScriptPolicy {
    pub fn new() -> Self {
        Self::default()
    }
}

const DEG_F: f32 = core::f32::consts::PI / 180.0;

struct View {
    /// Some(d): visible enemy at distance d. None: no clear line (or none alive).
    visible: Option<f32>,
    /// nearest-slot enemy bearing (hull frame) — always known while an enemy lives
    bearing: f32,
    enemy_alive: bool,
    ally_bearing: Option<f32>,
    ally_dist: Option<f32>,
    /// per-ray wall distance (70 = no wall); k=0 dead ahead, k=1 +30°, k=11 −30°
    wall_d: [f32; 12],
    hp: f32,
    ammo: f32,
    reload: f32,
    turret_rel: f32,
}

fn parse_view(obs: &[f32]) -> View {
    let b1 = obs[9].atan2(obs[10]);
    let b2 = obs[12].atan2(obs[13]);
    let d1 = obs[11]; // 0 = no LOS
    let d2 = obs[14];
    let enemy_alive = obs[10].abs() + obs[13].abs() > 1e-6;
    let visible = if d1 > 0.001 {
        Some(d1 * 141.42)
    } else if d2 > 0.001 {
        Some(d2 * 141.42)
    } else {
        None
    };
    // bearing of the slot we would shoot at: prefer the visible one
    let bearing = if d1 > 0.001 {
        b1
    } else if d2 > 0.001 {
        b2
    } else {
        b1
    };
    let ally = if obs[20] > 0.5 {
        Some((obs[17] * 141.42, obs[15].atan2(obs[16])))
    } else {
        None
    };
    let mut wall_d = [70.0f32; 12];
    for k in 0..12usize {
        let base = 21 + k * 5;
        if obs[base + 1] > 0.5 {
            wall_d[k] = obs[base] * 70.0;
        }
    }
    View {
        visible,
        bearing,
        enemy_alive,
        ally_bearing: ally.map(|a| a.1),
        ally_dist: ally.map(|a| a.0),
        wall_d,
        hp: obs[0],
        ammo: obs[1],
        reload: obs[2],
        turret_rel: obs[7].atan2(obs[8]),
    }
}

impl Policy for ScriptPolicy {
    fn act(&mut self, obs: &[f32], _stochastic: bool) -> u8 {
        let v = parse_view(obs);
        // stuck tracking (own position from the observation)
        let myx = obs[3] * 100.0;
        let myy = obs[4] * 100.0;
        if self.last_x >= 0.0 {
            let moved = ((myx - self.last_x) * (myx - self.last_x) + (myy - self.last_y) * (myy - self.last_y)).sqrt();
            if moved < 0.05 {
                self.stuck = (self.stuck + 1).min(999);
            } else {
                self.stuck = 0;
            }
        }
        self.last_x = myx;
        self.last_y = myy;
        if !v.enemy_alive {
            return A_IDLE;
        }
        let hull_err = wrap_angle(v.bearing);
        let ed_visible = v.visible.unwrap_or(999.0);
        // 1) out of ammo → survive, keep distance
        if v.ammo < 0.04 {
            if ed_visible < 42.0 {
                if hull_err.abs() < 20.0 * DEG_F {
                    return A_BACK;
                }
                return if hull_err > 0.0 { A_HULL_R } else { A_HULL_L };
            }
            return A_IDLE;
        }
        // 2) fire control (only with a clear line of sight)
        if let Some(ed) = v.visible {
            let turret_err = wrap_angle(v.turret_rel - v.bearing);
            // ally in the line? (2v2)
            if let (Some(ab), Some(ad)) = (v.ally_bearing, v.ally_dist) {
                let aerr = wrap_angle(ab - v.bearing);
                if aerr.abs() < 8.0 * DEG_F && ad < ed - 1.0 {
                    return if hull_err > 0.0 { A_HULL_R } else { A_HULL_L };
                }
            }
            let lateral = turret_err.abs() * ed;
            // turret resolution is 10°/step → worst lock ≈ 5°; at ed ≤ 26
            // that is ≤ 2.27 lateral, inside the 2.55 hit radius
            if v.reload < 0.02 && lateral < 2.55 && ed < 30.0 {
                return A_FIRE;
            }
        }
        // 3) turret tracks a visible enemy. err>0 → the turret angle must
        //    DECREASE → A_TUR_L.
        if let Some(ed) = v.visible {
            let turret_err = wrap_angle(v.turret_rel - v.bearing);
            if turret_err.abs() > 5.0 * DEG_F && ed < 70.0 {
                return if turret_err > 0.0 { A_TUR_L } else { A_TUR_R };
            }
        }
        // 4) low hp & just fired → back off
        if v.hp < 0.32 && v.reload > 0.5 {
            let away = wrap_angle(v.bearing + core::f32::consts::PI);
            if away.abs() < 20.0 * DEG_F {
                return A_FWD;
            }
            return if away > 0.0 { A_HULL_R } else { A_HULL_L };
        }
        // 5) navigate toward the enemy. The physics pushout slides the tank
        //    along wall faces when driving at them diagonally — so we just
        //    drive; a stuck counter breaks head-on deadlocks.
        if v.visible.is_none() || ed_visible > 16.0 {
            if self.stuck > 10 {
                self.stuck -= 1;
                return A_HULL_R; // sweep the hull until we shear off the wall
            }
            if hull_err.abs() < 30.0 * DEG_F {
                return A_FWD;
            }
            return if hull_err > 0.0 { A_HULL_R } else { A_HULL_L };
        }
        // 6) reached the engagement pocket
        self.stuck = 0;
        if ed_visible < 9.0 {
            if hull_err.abs() < 30.0 * DEG_F {
                return A_BACK;
            }
            return if hull_err > 0.0 { A_HULL_R } else { A_HULL_L };
        }
        A_IDLE
    }

    fn reset(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
        self.stuck = 0;
        self.last_x = -1.0;
        self.last_y = -1.0;
    }

    fn kind(&self) -> &'static str {
        "script"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tank_core::league::play_match;
    use tank_core::policy::RandomPolicy;

    fn wr_vs(games: u32, mk_other: fn() -> Box<dyn Policy>, seed0: u64) -> (f32, u32, u32) {
        let cfg = GameConfig::default();
        let (mut wins, mut draws) = (0u32, 0u32);
        for g in 0..games {
            let mut t0: Vec<Box<dyn Policy>> = vec![Box::new(ScriptPolicy::new())];
            let mut t1: Vec<Box<dyn Policy>> = vec![mk_other()];
            if g % 2 == 1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            let r = play_match(&mut t0, &mut t1, (g as usize) % 3, seed0 + g as u64, cfg);
            let as_t0 = g % 2 == 0;
            match r.winner {
                Some(w) => {
                    if (w == 0) == as_t0 {
                        wins += 1;
                    }
                }
                None => draws += 1,
            }
        }
        (wins as f32 / games as f32, wins, draws)
    }

    #[test]
    fn script_beats_random_overwhelmingly() {
        let mut tot_w = 0u32;
        let mut tot_d = 0u32;
        let mut worst = 1.0f32;
        for base in [1000u64, 31337, 777] {
            let (wr, w, d) = wr_vs(12, || Box::new(RandomPolicy::new()), base);
            worst = worst.min(wr);
            tot_w += w;
            tot_d += d;
        }
        let wr = tot_w as f32 / 36.0;
        assert!(wr >= 0.9, "script vs random win rate {wr} (w{tot_w} d{tot_d}, worst {worst})");
    }

    #[test]
    fn script_kills_idle_enemy() {
        use tank_core::policy::IdlePolicy;
        let cfg = GameConfig::default();
        let mut sim = tank_core::MatchSim::new(Mode::Duel1v1, 0, cfg);
        let mut script = ScriptPolicy::new();
        let mut idle = IdlePolicy;
        script.reset(1);
        while !sim.done {
            let a0 = script.act(&sim.obs(0), false);
            let a1 = idle.act(&sim.obs(1), false);
            sim.act(&[a0, a1]);
        }
        assert!(sim.winner == Some(0), "script could not kill an idle tank: hp={}", sim.tanks[1].hp);
        assert!(sim.acc[0].hits >= 3, "hits={}", sim.acc[0].hits);
        assert!(sim.step < 500, "took {} steps", sim.step);
    }
}


