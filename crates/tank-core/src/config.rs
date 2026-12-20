//! Shared game constants — the single source of truth for every module
//! (simulator, perception, rewards, all eight learning algorithms).

/// Global action ids (discrete, single action per step).
pub const A_IDLE: u8 = 0;
pub const A_FWD: u8 = 1;
pub const A_BACK: u8 = 2;
pub const A_HULL_L: u8 = 3;
pub const A_HULL_R: u8 = 4;
pub const A_TUR_L: u8 = 5;
pub const A_TUR_R: u8 = 6;
pub const A_FIRE: u8 = 7;
pub const ACTIONS: u8 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Duel1v1,
    Team2v2,
}

impl Mode {
    pub fn tanks_per_team(self) -> usize {
        match self {
            Mode::Duel1v1 => 1,
            Mode::Team2v2 => 2,
        }
    }
    pub fn max_steps(self) -> u32 {
        match self {
            Mode::Duel1v1 => 600,
            Mode::Team2v2 => 800,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Mode::Duel1v1 => "1v1",
            Mode::Team2v2 => "2v2",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GameConfig {
    pub world_w: f32,
    pub world_h: f32,
    pub tank_r: f32,
    pub move_fwd: f32,
    pub move_back: f32,
    pub hull_turn: f32,  // radians / step
    pub turret_turn: f32, // radians / step
    pub reload_steps: u32,
    pub start_ammo: u32,
    pub max_hp: f32,
    pub damage: f32,
    pub proj_speed: f32,
    pub proj_r: f32,
    pub muzzle: f32,
    pub ray_count: usize,
    pub ray_range: f32,
    // reward shaping (shared baseline for every algorithm)
    pub r_hit: f32,
    pub r_hit_taken: f32,
    pub r_kill: f32,
    pub r_death: f32,
    pub r_alive_step: f32,
    pub r_ammo_empty: f32,
    pub r_friendly_hit: f32,
}

pub const DEG: f32 = core::f32::consts::PI / 180.0;

impl Default for GameConfig {
    fn default() -> Self {
        GameConfig {
            world_w: 100.0,
            world_h: 100.0,
            tank_r: 2.2,
            move_fwd: 0.6,
            move_back: 0.40,
            hull_turn: 5.5 * DEG,
            turret_turn: 10.0 * DEG,
            reload_steps: 16,
            start_ammo: 24,
            max_hp: 100.0,
            damage: 34.0,
            proj_speed: 3.4,
            proj_r: 0.35,
            muzzle: 2.6,
            ray_count: 12,
            ray_range: 70.0,
            r_hit: 10.0,
            r_hit_taken: -10.0,
            r_kill: 50.0,
            r_death: -50.0,
            r_alive_step: 0.1,
            r_ammo_empty: -0.5,
            r_friendly_hit: -5.0,
        }
    }
}

/// Fixed observation layout (OBS_DIM = 93):
///   [0..9)    self: hp/100, ammo/start_ammo, reload/reload_steps,
///             x/100, y/100, sin(hull), cos(hull),
///             sin(turret-hull), cos(turret-hull)
///   [9..15)   enemies (2 slots, nearest first): sin(rel bearing),
///             cos(rel bearing), dist/diag — enemy hp/ammo/reload hidden (POMDP)
///   [15..21)  ally: sin, cos, dist, hp/100, reload/reload_steps, alive
///   [21..93)  12 rays (hull frame, 30° apart), each:
///             [min(d,range)/range, onehot5(none|wall|enemy|ally|proj)] —
///             5 slots per ray in order [dist, oh(4)]
pub const OBS_DIM: usize = 93;
pub const RAY_ONEHOT: [usize; 5] = [0, 1, 2, 3, 4]; // none, wall, enemy, ally, projectile

pub const FP_DIM: usize = 10;
