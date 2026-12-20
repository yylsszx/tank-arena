//! Arena maps. Every map is exactly 180°-rotation symmetric about (50,50),
//! so both teams face identical geometry (competitive fairness).

use crate::config::GameConfig;
use crate::geom::{Rect, V2};
use crate::rng::Rng;
use std::sync::OnceLock;

pub struct MapDef {
    pub name: &'static str,
    pub cn: &'static str,
    pub obstacles: Vec<Rect>,
    /// [team][slot]; 1v1 uses slot 0 only, 2v2 uses both.
    pub spawns: [[V2; 2]; 2],
}

impl MapDef {
    /// Obstacles used for raycasting & LOS: real obstacles + 4 boundary walls
    /// (so rays report the arena edge as `wall`).
    pub fn ray_blockers(&self) -> Vec<Rect> {
        let mut v = self.obstacles.clone();
        v.push(Rect::new(50.0, -2.0, 54.0, 2.0));
        v.push(Rect::new(50.0, 102.0, 54.0, 2.0));
        v.push(Rect::new(-2.0, 50.0, 2.0, 54.0));
        v.push(Rect::new(102.0, 50.0, 2.0, 54.0));
        v
    }
}

fn r(cx: f32, cy: f32, hw: f32, hh: f32) -> Rect {
    Rect::new(cx, cy, hw, hh)
}

fn maps_vec() -> Vec<MapDef> {
    vec![
        // ---- Map 0: crossfire 十字场 ------------------------------------
        MapDef {
            name: "crossfire",
            cn: "十字场",
            obstacles: vec![
                r(50.0, 50.0, 5.0, 5.0),
                r(24.0, 32.0, 7.0, 4.0),
                r(76.0, 68.0, 7.0, 4.0),
                r(32.0, 76.0, 4.0, 7.0),
                r(68.0, 24.0, 4.0, 7.0),
                r(50.0, 14.0, 3.0, 7.0),
                r(50.0, 86.0, 3.0, 7.0),
            ],
            spawns: [
                [V2::new(13.0, 13.0), V2::new(10.0, 30.0)],
                [V2::new(87.0, 87.0), V2::new(90.0, 70.0)],
            ],
        },
        // ---- Map 1: lanes 走廊 -----------------------------------------
        MapDef {
            name: "lanes",
            cn: "走廊",
            obstacles: vec![
                r(50.0, 50.0, 9.0, 2.0),
                r(30.0, 26.0, 2.0, 13.0),
                r(70.0, 74.0, 2.0, 13.0),
                r(70.0, 26.0, 2.0, 13.0),
                r(30.0, 74.0, 2.0, 13.0),
                r(12.0, 50.0, 3.0, 4.0),
                r(88.0, 50.0, 3.0, 4.0),
                r(50.0, 10.0, 3.0, 6.0),
                r(50.0, 90.0, 3.0, 6.0),
            ],
            spawns: [
                [V2::new(10.0, 10.0), V2::new(8.0, 32.0)],
                [V2::new(90.0, 90.0), V2::new(92.0, 68.0)],
            ],
        },
        // ---- Map 2: bunkers 掩体阵 --------------------------------------
        MapDef {
            name: "bunkers",
            cn: "掩体阵",
            obstacles: vec![
                r(20.0, 20.0, 3.0, 3.0),
                r(80.0, 80.0, 3.0, 3.0),
                r(20.0, 80.0, 3.0, 3.0),
                r(80.0, 20.0, 3.0, 3.0),
                r(50.0, 34.0, 3.0, 6.0),
                r(50.0, 66.0, 3.0, 6.0),
                r(34.0, 50.0, 6.0, 3.0),
                r(66.0, 50.0, 6.0, 3.0),
                r(50.0, 50.0, 4.0, 4.0),
                r(50.0, 12.0, 2.5, 2.5),
                r(50.0, 88.0, 2.5, 2.5),
            ],
            spawns: [
                [V2::new(12.0, 12.0), V2::new(10.0, 28.0)],
                [V2::new(88.0, 88.0), V2::new(90.0, 72.0)],
            ],
        },
    ]
}

pub fn maps() -> &'static [MapDef] {
    static MAPS: OnceLock<Vec<MapDef>> = OnceLock::new();
    MAPS.get_or_init(maps_vec)
}

pub fn map(name: &str) -> Option<&'static MapDef> {
    maps().iter().find(|m| m.name == name)
}

/// Randomly rotate/reflect? Not needed — maps are already fair.
/// Pick the map index (mod rotation) for a match.
pub fn map_at(idx: usize) -> &'static MapDef {
    let ms = maps();
    &ms[idx % ms.len()]
}

/// Verify at startup: no spawn overlaps an obstacle, and each map is 180°
/// symmetric (every obstacle has a rotated counterpart).
pub fn validate_maps(cfg: &GameConfig) -> Result<(), String> {
    for m in maps() {
        // symmetry: for each obstacle, the 180°-rotated rect must exist.
        for o in &m.obstacles {
            let want = Rect::new(100.0 - o.cx, 100.0 - o.cy, o.hw, o.hh);
            let ok = m
                .obstacles
                .iter()
                .any(|x| (x.cx - want.cx).abs() < 1e-3 && (x.cy - want.cy).abs() < 1e-3 && (x.hw - want.hw).abs() < 1e-3 && (x.hh - want.hh).abs() < 1e-3);
            if !ok {
                return Err(format!("map {} not 180-symmetric: obstacle {:?}", m.name, o));
            }
        }
        // spawn clearance
        for team in 0..2usize {
            for slot in 0..2usize {
                let p = m.spawns[team][slot];
                for o in &m.obstacles {
                    let d = o.dist_to_point(p);
                    if d < cfg.tank_r + 0.5 {
                        return Err(format!("map {} spawn t{}s{} too close to obstacle: d={:.2}", m.name, team, slot, d));
                    }
                }
                if p.x < cfg.tank_r || p.x > 100.0 - cfg.tank_r || p.y < cfg.tank_r || p.y > 100.0 - cfg.tank_r {
                    return Err(format!("map {} spawn out of bounds", m.name));
                }
            }
        }
    }
    Ok(())
}

/// Deterministic “which map next” for leagues.
pub fn map_for_round(seed: u64, round: usize, mcount: usize) -> usize {
    let s = Rng::mix_seed(&[seed, round as u64, 0xBEEF]);
    (s % mcount as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_valid() {
        let cfg = GameConfig::default();
        validate_maps(&cfg).expect("map validation");
    }

    #[test]
    fn spawn_pairs_symmetric() {
        for m in maps() {
            for slot in 0..2 {
                let a = m.spawns[0][slot];
                let b = m.spawns[1][slot];
                assert!((a.x + b.x - 100.0).abs() < 1e-4 && (a.y + b.y - 100.0).abs() < 1e-4, "{}", m.name);
            }
        }
    }
}
