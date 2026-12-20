//! The match simulator: tanks, projectiles, one-step physics, rewards,
//! events, and behavior statistics. Fully deterministic given the action
//! sequence (the simulator itself uses no RNG).

use crate::arena::MapDef;
use crate::config::*;
use crate::geom::{los_blocked, wrap_angle, Rect, V2};
use crate::obs;
use crate::stats::{fingerprint, Accum};

#[derive(Clone, Debug)]
pub struct TankState {
    pub team: u8,
    pub slot: u8,
    pub x: f32,
    pub y: f32,
    /// hull heading, radians, absolute
    pub hull: f32,
    /// turret heading, radians, absolute (independent of hull; hull turns
    /// carry the turret along)
    pub turret: f32,
    pub hp: f32,
    pub ammo: u32,
    /// remaining reload steps; 0 = ready
    pub reload: u32,
    pub alive: bool,
}

impl TankState {
    pub fn pos(&self) -> V2 {
        V2::new(self.x, self.y)
    }
}

#[derive(Clone, Debug)]
pub struct Projectile {
    pub x: f32,
    pub y: f32,
    pub dx: f32,
    pub dy: f32,
    pub team: u8,
    pub owner: u8, // global tank index
    pub alive: bool,
}

#[derive(Clone, Debug)]
pub enum Event {
    Fire { tank: usize },
    Hit { shooter: usize, victim: usize, dmg: f32 },
    Death { victim: usize, shooter: usize },
}

pub struct MatchSim {
    pub cfg: GameConfig,
    pub map: &'static MapDef,
    pub mode: Mode,
    pub map_idx: usize,
    pub(crate) ray_blockers: Vec<Rect>,
    pub tanks: Vec<TankState>,
    pub projs: Vec<Projectile>,
    pub step: u32,
    pub done: bool,
    pub winner: Option<u8>,
    /// true if the episode ended by the step limit (not a real terminal —
    /// value functions should bootstrap through it)
    pub time_limit: bool,
    /// cumulative reward per tank
    pub rewards: Vec<f32>,
    /// reward per tank for the *last* step only
    pub step_rewards: Vec<f32>,
    pub events: Vec<Event>,
    pub acc: Vec<Accum>,
    /// final fingerprint per tank (filled once the episode is done)
    pub fps: Vec<[f32; FP_DIM]>,
}

impl MatchSim {
    pub fn new(mode: Mode, map_idx: usize, cfg: GameConfig) -> MatchSim {
        let map = crate::arena::map_at(map_idx);
        let mut tanks = Vec::new();
        for team in 0u8..2 {
            for slot in 0..mode.tanks_per_team() as u8 {
                let p = map.spawns[team as usize][slot as usize];
                let hull = (50.0 - p.y).atan2(50.0 - p.x);
                tanks.push(TankState {
                    team,
                    slot,
                    x: p.x,
                    y: p.y,
                    hull,
                    turret: hull,
                    hp: cfg.max_hp,
                    ammo: cfg.start_ammo,
                    reload: 0,
                    alive: true,
                });
            }
        }
        let n = tanks.len();
        MatchSim {
            ray_blockers: map.ray_blockers(),
            map,
            map_idx,
            mode,
            cfg,
            tanks,
            projs: Vec::new(),
            step: 0,
            done: false,
            winner: None,
            time_limit: false,
            rewards: vec![0.0; n],
            step_rewards: vec![0.0; n],
            events: Vec::new(),
            acc: vec![Accum::default(); n],
            fps: Vec::new(),
        }
    }

    pub fn obs(&self, idx: usize) -> [f32; OBS_DIM] {
        obs::build(self, idx)
    }

    /// Advance one tick. `actions[i]` is the action of tank i.
    pub fn act(&mut self, actions: &[u8]) {
        debug_assert_eq!(actions.len(), self.tanks.len());
        if self.done {
            return;
        }
        let n = self.tanks.len();
        self.events.clear();
        for i in 0..n {
            self.step_rewards[i] = 0.0;
        }
        // 1) reload tick
        for i in 0..n {
            if self.tanks[i].reload > 0 {
                self.tanks[i].reload -= 1;
            }
        }
        // 2) movement & turning
        let mut newpos: Vec<V2> = self.tanks.iter().map(|t| t.pos()).collect();
        for i in 0..n {
            if !self.tanks[i].alive {
                continue;
            }
            let a = actions.get(i).copied().unwrap_or(A_IDLE);
            let hull = self.tanks[i].hull;
            let turret = self.tanks[i].turret;
            let mut p = newpos[i];
            match a {
                A_FWD => {
                    p.x += hull.cos() * self.cfg.move_fwd;
                    p.y += hull.sin() * self.cfg.move_fwd;
                    newpos[i] = p;
                }
                A_BACK => {
                    p.x -= hull.cos() * self.cfg.move_back;
                    p.y -= hull.sin() * self.cfg.move_back;
                    newpos[i] = p;
                }
                A_HULL_L => {
                    self.tanks[i].hull = wrap_angle(hull - self.cfg.hull_turn);
                    self.tanks[i].turret = wrap_angle(turret - self.cfg.hull_turn);
                }
                A_HULL_R => {
                    self.tanks[i].hull = wrap_angle(hull + self.cfg.hull_turn);
                    self.tanks[i].turret = wrap_angle(turret + self.cfg.hull_turn);
                }
                A_TUR_L => self.tanks[i].turret = wrap_angle(turret - self.cfg.turret_turn),
                A_TUR_R => self.tanks[i].turret = wrap_angle(turret + self.cfg.turret_turn),
                A_FIRE => self.try_fire(i),
                _ => {}
            }
        }
        // 3) clamp to bounds & push out of obstacles
        for i in 0..n {
            if !self.tanks[i].alive {
                continue;
            }
            let r = self.cfg.tank_r;
            let mut q = newpos[i];
            q.x = q.x.clamp(r, self.cfg.world_w - r);
            q.y = q.y.clamp(r, self.cfg.world_h - r);
            for o in &self.map.obstacles {
                q = o.pushout_circle(q, r);
            }
            newpos[i] = q;
        }
        // 4) tank-tank separation
        let min = self.cfg.tank_r * 2.0;
        for _round in 0..8 {
            let mut changed = false;
            for i in 0..n {
                for j in (i + 1)..n {
                    if !self.tanks[i].alive || !self.tanks[j].alive {
                        continue;
                    }
                    let d = V2::dist(newpos[i], newpos[j]);
                    if d < min && d > 1e-6 {
                        let push = (min - d) * 0.5;
                        let ux = (newpos[j].x - newpos[i].x) / d;
                        let uy = (newpos[j].y - newpos[i].y) / d;
                        newpos[i].x -= ux * push;
                        newpos[i].y -= uy * push;
                        newpos[j].x += ux * push;
                        newpos[j].y += uy * push;
                        changed = true;
                    } else if d <= 1e-6 {
                        newpos[j].x += 0.1;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        // 5) commit positions, accumulate movement stats
        for i in 0..n {
            if !self.tanks[i].alive {
                continue;
            }
            let d = V2::dist(newpos[i], self.tanks[i].pos());
            self.acc[i].dist_moved += d;
            self.tanks[i].x = newpos[i].x;
            self.tanks[i].y = newpos[i].y;
            self.acc[i].steps += 1;
            self.acc[i].on_action(actions.get(i).copied().unwrap_or(A_IDLE));
        }
        // 6) projectiles
        self.update_projectiles();
        // 7) per-step rewards
        for i in 0..n {
            if !self.tanks[i].alive {
                continue;
            }
            let mut r = self.cfg.r_alive_step;
            if self.tanks[i].ammo == 0 {
                r += self.cfg.r_ammo_empty;
            }
            self.step_rewards[i] += r;
            self.rewards[i] += r;
        }
        self.step += 1;
        // 8) behavior stats that need geometry
        self.update_behavior_stats();
        // 9) termination
        let a0 = self.tanks.iter().filter(|t| t.team == 0 && t.alive).count();
        let a1 = self.tanks.iter().filter(|t| t.team == 1 && t.alive).count();
        if a0 == 0 || a1 == 0 {
            self.done = true;
            self.winner = match (a0, a1) {
                (0, 0) => None,
                (0, _) => Some(1),
                (_, 0) => Some(0),
                _ => None,
            };
        } else if self.step >= self.mode.max_steps() {
            self.done = true;
            self.time_limit = true;
            // competitive adjudication at the step limit: the team with more
            // remaining total HP takes the win (equal HP stays a draw).
            let hp0: f32 = self.tanks.iter().filter(|t| t.team == 0).map(|t| t.hp.max(0.0)).sum();
            let hp1: f32 = self.tanks.iter().filter(|t| t.team == 1).map(|t| t.hp.max(0.0)).sum();
            if (hp0 - hp1).abs() > 1e-4 {
                self.winner = Some(if hp0 > hp1 { 0 } else { 1 });
            }
        }
        if self.done {
            self.fps = self.acc.iter().map(|a| fingerprint(a, &self.cfg)).collect();
        }
    }

    fn try_fire(&mut self, i: usize) {
        if !self.tanks[i].alive || self.tanks[i].reload > 0 || self.tanks[i].ammo == 0 {
            return;
        }
        let (sn, cs) = self.tanks[i].turret.sin_cos();
        let mx = self.tanks[i].x + self.cfg.muzzle * cs;
        let my = self.tanks[i].y + self.cfg.muzzle * sn;
        self.tanks[i].ammo -= 1;
        self.tanks[i].reload = self.cfg.reload_steps;
        self.acc[i].shots += 1;
        self.projs.push(Projectile {
            x: mx,
            y: my,
            dx: cs,
            dy: sn,
            team: self.tanks[i].team,
            owner: i as u8,
            alive: true,
        });
        self.events.push(Event::Fire { tank: i });
    }

    fn update_projectiles(&mut self) {
        let cfg = self.cfg; // Copy
        let mut projs = std::mem::take(&mut self.projs);
        for p in projs.iter_mut() {
            if !p.alive {
                continue;
            }
            if self.proj_blocked(p.x, p.y) {
                p.alive = false;
                continue;
            }
            let sub = 3u32;
            for _s in 0..sub {
                let nx = p.x + p.dx * cfg.proj_speed / sub as f32;
                let ny = p.y + p.dy * cfg.proj_speed / sub as f32;
                if self.proj_blocked(nx, ny) {
                    p.alive = false;
                    break;
                }
                p.x = nx;
                p.y = ny;
                let mut hit: Option<usize> = None;
                for (ti, t) in self.tanks.iter().enumerate() {
                    if !t.alive || ti as u8 == p.owner {
                        continue;
                    }
                    let dx = t.x - p.x;
                    let dy = t.y - p.y;
                    let rr = cfg.tank_r + cfg.proj_r;
                    if dx * dx + dy * dy < rr * rr {
                        hit = Some(ti);
                        break;
                    }
                }
                if let Some(victim) = hit {
                    p.alive = false;
                    let shooter = p.owner as usize;
                    let friendly = self.tanks[shooter].team == self.tanks[victim].team;
                    self.events.push(Event::Hit { shooter, victim, dmg: cfg.damage });
                    self.rewards[shooter] += cfg.r_hit;
                    self.step_rewards[shooter] += cfg.r_hit;
                    self.rewards[victim] += cfg.r_hit_taken;
                    self.step_rewards[victim] += cfg.r_hit_taken;
                    self.acc[shooter].hits += 1;
                    self.acc[victim].hits_taken += 1;
                    if friendly {
                        self.rewards[shooter] += cfg.r_friendly_hit;
                        self.step_rewards[shooter] += cfg.r_friendly_hit;
                    }
                    let v = &mut self.tanks[victim];
                    v.hp -= cfg.damage;
                    if v.hp <= 0.0 {
                        v.alive = false;
                        self.events.push(Event::Death { victim, shooter });
                        self.rewards[shooter] += cfg.r_kill;
                        self.step_rewards[shooter] += cfg.r_kill;
                        self.rewards[victim] += cfg.r_death;
                        self.step_rewards[victim] += cfg.r_death;
                        self.acc[shooter].kills += 1;
                    }
                    break;
                }
            }
        }
        self.projs = projs;
        self.projs.retain(|p| p.alive);
    }

    fn proj_blocked(&self, x: f32, y: f32) -> bool {
        if x < 0.0 || x > self.cfg.world_w || y < 0.0 || y > self.cfg.world_h {
            return true;
        }
        let p = V2::new(x, y);
        self.map.obstacles.iter().any(|o| o.contains(p))
    }

    fn update_behavior_stats(&mut self) {
        let obstacles = &self.map.obstacles;
        let tanks = &self.tanks;
        let n = tanks.len();
        for i in 0..n {
            if !tanks[i].alive {
                continue;
            }
            let me = tanks[i].pos();
            let min_obs = obstacles
                .iter()
                .map(|o| o.dist_to_point(me))
                .fold(f32::INFINITY, f32::min);
            if min_obs <= 6.0 {
                self.acc[i].cover_steps += 1;
            }
            let mut any_enemy = false;
            let mut any_los = false;
            let mut flank = false;
            let mut best_track: Option<f32> = None;
            let mut nearest_enemy_dist = f32::INFINITY;
            for j in 0..n {
                if tanks[j].team == tanks[i].team || !tanks[j].alive {
                    continue;
                }
                any_enemy = true;
                let e = tanks[j].pos();
                let d = V2::dist(me, e);
                nearest_enemy_dist = nearest_enemy_dist.min(d);
                if !los_blocked(me, e, obstacles) {
                    any_los = true;
                    let bearing = (e.y - me.y).atan2(e.x - me.x);
                    let err = wrap_angle(tanks[i].turret - bearing).abs();
                    if best_track.map_or(true, |b| err < b) {
                        best_track = Some(err);
                    }
                    let from_e = (me.y - e.y).atan2(me.x - e.x);
                    if wrap_angle(from_e - tanks[j].hull).abs() > 100.0 * DEG {
                        flank = true;
                    }
                }
            }
            if any_enemy && !any_los {
                self.acc[i].no_los_steps += 1;
            }
            if flank {
                self.acc[i].flank_steps += 1;
            }
            if best_track.map_or(false, |err| err < 10.0 * DEG) {
                self.acc[i].track_steps += 1;
            }
            if tanks[i].reload > 8 && nearest_enemy_dist.is_finite() {
                self.acc[i].reload_keep_sum += nearest_enemy_dist;
                self.acc[i].reload_keep_n += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ACTIONS;
    use crate::rng::Rng;

    fn sim(map_idx: usize) -> MatchSim {
        MatchSim::new(Mode::Duel1v1, map_idx, GameConfig::default())
    }

    #[test]
    fn spawns_alive_and_ready() {
        for mi in 0..crate::arena::maps().len() {
            let s = sim(mi);
            assert_eq!(s.tanks.len(), 2);
            assert!(s.tanks[0].alive && s.tanks[1].alive);
            assert_eq!(s.tanks[0].reload, 0);
            assert_eq!(s.tanks[0].ammo, 24);
            assert_eq!(s.tanks[0].hp, 100.0);
            let o = s.obs(0);
            assert_eq!(o.len(), OBS_DIM);
        }
    }

    #[test]
    fn deterministic_replay() {
        let mut a = sim(0);
        let mut b = sim(0);
        let mut rng = Rng::new(42);
        while !a.done {
            let acts: Vec<u8> = (0..2).map(|_| rng.below(ACTIONS as u32) as u8).collect();
            a.act(&acts);
            b.act(&acts);
            for k in 0..2 {
                assert_eq!(a.tanks[k].x.to_bits(), b.tanks[k].x.to_bits(), "x mismatch");
                assert_eq!(a.tanks[k].y.to_bits(), b.tanks[k].y.to_bits());
                assert_eq!(a.rewards[k].to_bits(), b.rewards[k].to_bits());
            }
        }
    }

    #[test]
    fn fire_hits_and_kills() {
        let mut s = sim(0);
        // open lane above the center block on map 0 (y = 62)
        s.tanks[0].x = 40.0;
        s.tanks[0].y = 62.0;
        s.tanks[0].hull = 0.0;
        s.tanks[0].turret = 0.0;
        s.tanks[1].x = 60.0;
        s.tanks[1].y = 62.0;
        s.tanks[1].hull = core::f32::consts::PI;
        s.tanks[1].turret = core::f32::consts::PI;
        let mut volleys = 0;
        while !s.done && volleys < 6 {
            for _ in 0..8 {
                if s.done {
                    break;
                }
                s.act(&[A_FIRE, A_IDLE]);
            }
            if s.done {
                break;
            }
            for _ in 0..24 {
                if s.done {
                    break;
                }
                s.act(&[A_IDLE, A_IDLE]);
            }
            volleys += 1;
        }
        assert_eq!(s.acc[0].shots, 3, "shots");
        assert_eq!(s.acc[0].hits, 3, "hits");
        assert_eq!(s.acc[1].hits_taken, 3);
        assert!(s.done);
        assert_eq!(s.winner, Some(0));
        assert!(!s.tanks[1].alive);
        let expect = 10.0 * 3.0 + 50.0 + 0.1 * s.step as f32;
        assert!((s.rewards[0] - expect).abs() < 1.0, "r0={} expect={expect}", s.rewards[0]);
        // tank1: -10*3 (hit) -50 (death) + 0.1*steps while alive
        let t1_steps = s.acc[1].steps as f32;
        let expect1 = -30.0 - 50.0 + 0.1 * t1_steps;
        assert!((s.rewards[1] - expect1).abs() < 1.0, "r1={} expect={expect1}", s.rewards[1]);
    }

    #[test]
    fn timeout_draw() {
        let mut s = sim(0);
        let mut i = 0;
        while !s.done {
            s.act(&[A_IDLE, A_IDLE]);
            i += 1;
            assert!(i <= 601, "ran past limit");
        }
        assert!(s.time_limit);
        assert_eq!(s.winner, None);
        assert_eq!(s.step, 600);
        assert!((s.rewards[0] - 60.0).abs() < 1e-3, "{}", s.rewards[0]);
        assert_eq!(s.fps.len(), 2);
        assert!(s.fps[0][4] > 0.99, "idle ratio should be ~1, got {:?}", s.fps[0]);
    }

    #[test]
    fn obs_dims_and_ranges() {
        let s = sim(0);
        let o = s.obs(0);
        for v in o {
            assert!((-1.0 <= v && v <= 1.0001), "obs out of range: {v}");
        }
        assert!((o[0] - 1.0).abs() < 1e-4); // hp full
        assert!(o[1] > 0.9); // ammo full
        assert!(o[2] < 1e-4); // reload ready
        assert!(o[3] > 0.0 && o[3] < 1.0);
        // enemy bearing slot: enemy is at (87,87), we at (13,13) on map 0
        let bearing = ((87.0 - 13.0) as f32).atan2(87.0 - 13.0); // 45°
        let hull = s.tanks[0].hull;
        let rel = wrap_angle(bearing - hull);
        assert!((o[9] - rel.sin()).abs() < 1e-3, "o9={} rel={:?}", o[9], rel);
        assert!((o[10] - rel.cos()).abs() < 1e-3);
        // 1v1: ally block all zeros, enemy slot2 zeros
        for k in 15..21 {
            assert_eq!(o[k], 0.0);
        }
        for k in 12..15 {
            assert_eq!(o[k], 0.0);
        }
        // some ray must see a wall from the spawn on map 0 (facing center block at ~53 units)
        let wall_rays = (0..12).any(|k| {
            let base = 21 + k * 5;
            o[base + 1] > 0.5
        });
        assert!(wall_rays, "no wall seen in rays: {:?}", &o[21..93]);
    }

    #[test]
    fn wall_stops_tank() {
        let mut s = sim(0);
        // march tank0 forward into the center block; it must not penetrate
        s.tanks[0].x = 50.0;
        s.tanks[0].y = 30.0;
        s.tanks[0].hull = core::f32::consts::FRAC_PI_2; // +y
        s.tanks[0].turret = s.tanks[0].hull;
        for _ in 0..60 {
            s.act(&[A_FWD, A_IDLE]);
        }
        // center block is (45..55, 45..55) → tank should sit at y ≈ 45 − 2.2
        assert!(s.tanks[0].y < 45.0, "y={}", s.tanks[0].y);
        assert!(s.tanks[0].y > 40.0, "y={}", s.tanks[0].y);
        assert!((s.tanks[0].x - 50.0).abs() < 1e-3);
    }

    #[test]
    fn tank_separation_no_overlap() {
        let mut s = MatchSim::new(Mode::Team2v2, 0, GameConfig::default());
        for t in &mut s.tanks {
            t.x = 20.0;
            t.y = 20.0;
        }
        for _ in 0..60 {
            let acts = [A_IDLE, A_IDLE, A_IDLE, A_IDLE];
            s.act(&acts);
        }
        for i in 0..s.tanks.len() {
            for j in (i + 1)..s.tanks.len() {
                let d = V2::dist(s.tanks[i].pos(), s.tanks[j].pos());
                assert!(d >= 2.0 * 2.2 - 0.4, "d={d}");
            }
        }
    }

    #[test]
    fn friendly_fire_penalized() {
        let mut s = MatchSim::new(Mode::Team2v2, 0, GameConfig::default());
        // both team-0 tanks at the same place facing +x; tank0 fires through
        // where tank1 stands → but owner-skip means tank0 cannot hit itself;
        // place tank1 directly in the line of fire of tank0.
        s.tanks[0].x = 30.0;
        s.tanks[0].y = 62.0;
        s.tanks[0].hull = 0.0;
        s.tanks[0].turret = 0.0;
        s.tanks[1].x = 40.0;
        s.tanks[1].y = 62.0;
        s.tanks[1].hull = 0.0;
        s.tanks[1].turret = 0.0;
        // move team1 tanks away so they don't interfere
        s.tanks[2].x = 88.0;
        s.tanks[2].y = 88.0;
        s.tanks[3].x = 90.0;
        s.tanks[3].y = 70.0;
        for _ in 0..8 {
            if s.done {
                break;
            }
            s.act(&[A_FIRE, A_IDLE, A_IDLE, A_IDLE]);
        }
        assert_eq!(s.acc[0].hits, 1);
        assert_eq!(s.tanks[1].hp, 66.0);
        // friendly hit: +10 (hit) −5 (friendly) + 0.1·steps alive bonus
        let expect = 10.0 - 5.0 + 0.1 * s.step as f32;
        assert!((s.rewards[0] - expect).abs() < 1e-3, "{} vs {expect}", s.rewards[0]);
    }
}
