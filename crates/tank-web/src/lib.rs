//! tank-web: wasm bindings for the arena.
//!
//! Exposed surface:
//!  - `SimHandle`      — play matches between checkpoint snapshots
//!  - `TrainerHandle`  — in-browser training (all 9 algorithms)
//!  - `league()`       — round-robin + fingerprints + cosine matrix
//!  - `eval_fingerprint_of()` — single-policy fingerprint panel

use serde_json::json;
use tank_algo::policy::{load_policy, load_policy_slot, PolicySnapshot};
use tank_core::config::{GameConfig, Mode, FP_DIM};
use tank_core::league::{round_robin, LeagueTeam};
use tank_core::policy::Policy;
use tank_core::rng::Rng;
use tank_core::stats::FP_LABELS;
use tank_core::MatchSim;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[wasm_bindgen]
pub fn init_wasm() {
    console_error_panic_hook::set_once();
}

fn parse_mode(s: &str) -> Mode {
    if s == "2v2" { Mode::Team2v2 } else { Mode::Duel1v1 }
}

// ------------------------------------------------------------------ battles

#[wasm_bindgen]
pub struct SimHandle {
    sim: MatchSim,
    red: Vec<Box<dyn Policy>>,
    blue: Vec<Box<dyn Policy>>,
    stochastic: bool,
}

fn team_from_json(v: &serde_json::Value) -> Vec<Box<dyn Policy>> {
    let mut out = Vec::new();
    if let Some(arr) = v.as_array() {
        for (slot, s) in arr.iter().enumerate() {
            let snap: PolicySnapshot = match serde_json::from_value(s.clone()) {
                Ok(x) => x,
                Err(_) => continue,
            };
            if let Ok(p) = load_policy_slot(&snap, slot.min(arr.len() - 1)) {
                out.push(p);
            }
        }
    }
    if out.is_empty() {
        out.push(Box::new(tank_algo::rules::ScriptPolicy::new()));
    }
    out
}

#[wasm_bindgen]
impl SimHandle {
    /// red/blue: JSON arrays of PolicySnapshot (1 or 2 entries).
    #[wasm_bindgen(constructor)]
    pub fn new(mode: &str, map: usize, red: &str, blue: &str, stochastic: bool, seed: f64) -> Result<SimHandle, JsValue> {
        let seed = seed as u64;
        let rv: serde_json::Value = serde_json::from_str(red).map_err(|e| e.to_string())?;
        let bv: serde_json::Value = serde_json::from_str(blue).map_err(|e| e.to_string())?;
        let mode = parse_mode(mode);
        let sim = MatchSim::new(mode, map, GameConfig::default());
        let mut red = team_from_json(&rv);
        let mut blue = team_from_json(&bv);
        for (i, p) in red.iter_mut().enumerate() {
            p.reset(Rng::mix_seed(&[seed, i as u64, 1]));
        }
        for (i, p) in blue.iter_mut().enumerate() {
            p.reset(Rng::mix_seed(&[seed, i as u64, 2]));
        }
        Ok(SimHandle { sim, red, blue, stochastic })
    }

    /// Advance up to `n` ticks; the returned frame carries ALL events that
    /// occurred during this call (not just the final tick).
    pub fn step(&mut self, n: usize) -> String {
        let mut collected: Vec<serde_json::Value> = Vec::new();
        for _ in 0..n {
            if self.sim.done {
                break;
            }
            let n = self.sim.tanks.len();
            let mut actions = vec![0u8; n];
            for i in 0..n {
                let obs = self.sim.obs(i);
                if i < self.red.len() {
                    actions[i] = self.red[i].act(&obs, self.stochastic);
                } else {
                    actions[i] = self.blue[i - self.red.len()].act(&obs, self.stochastic);
                }
            }
            self.sim.act(&actions);
            for e in &self.sim.events {
                collected.push(match e {
                    tank_core::Event::Fire { tank } => json!({"type": "fire", "tank": tank}),
                    tank_core::Event::Hit { shooter, victim, dmg } => json!({"type": "hit", "shooter": shooter, "victim": victim, "dmg": dmg}),
                    tank_core::Event::Death { victim, shooter } => json!({"type": "death", "victim": victim, "shooter": shooter}),
                });
            }
        }
        let mut f: serde_json::Value = serde_json::from_str(&self.frame()).unwrap();
        f["events"] = json!(collected);
        f.to_string()
    }

    /// Current state as JSON (rendering + HUD).
    pub fn frame(&self) -> String {
        let tanks: Vec<serde_json::Value> = self
            .sim
            .tanks
            .iter()
            .map(|t| {
                json!({
                    "x": t.x, "y": t.y, "hull": t.hull, "turret": t.turret,
                    "hp": t.hp, "ammo": t.ammo, "reload": t.reload,
                    "alive": t.alive, "team": t.team, "slot": t.slot,
                })
            })
            .collect();
        let projs: Vec<serde_json::Value> = self
            .sim
            .projs
            .iter()
            .map(|p| json!({"x": p.x, "y": p.y, "team": p.team}))
            .collect();
        let events: Vec<serde_json::Value> = self
            .sim
            .events
            .iter()
            .map(|e| match e {
                tank_core::Event::Fire { tank } => json!({"type": "fire", "tank": tank}),
                tank_core::Event::Hit { shooter, victim, dmg } => json!({"type": "hit", "shooter": shooter, "victim": victim, "dmg": dmg}),
                tank_core::Event::Death { victim, shooter } => json!({"type": "death", "victim": victim, "shooter": shooter}),
            })
            .collect();
        json!({
            "t": self.sim.step,
            "done": self.sim.done,
            "winner": self.sim.winner,
            "timeLimit": self.sim.time_limit,
            "tanks": tanks,
            "projs": projs,
            "events": events,
            "rewards": self.sim.rewards,
            "mapName": self.sim.map.name,
            "mapCn": self.sim.map.cn,
            "obstacles": self.sim.map.obstacles.iter().map(|o| json!({
                "cx": o.cx, "cy": o.cy, "hw": o.hw, "hh": o.hh,
            })).collect::<Vec<_>>(),
        })
        .to_string()
    }

    pub fn done(&self) -> bool {
        self.sim.done
    }
}

// ----------------------------------------------------------------- training

#[wasm_bindgen]
pub struct TrainerHandle {
    inner: Inner,
    total: u64,
}

enum Inner {
    Ga(tank_algo::ga::GaTrainer),
    Cmaes(tank_algo::cmaes::CmaesTrainer),
    Neat(tank_algo::neat::NeatTrainer),
    Ppo(tank_algo::ppo::PpoTrainer),
    Sdsac(tank_algo::sdsac::SdsacTrainer),
    R2d2(tank_algo::r2d2::R2d2Trainer),
    Maddpg(tank_algo::maddpg::MaddpgTrainer),
    Mappo(tank_algo::mappo::MappoTrainer),
}

impl Inner {
    fn tag(&self) -> &'static str {
        match self {
            Inner::Ga(_) => "ga",
            Inner::Cmaes(_) => "cmaes",
            Inner::Neat(_) => "neat",
            Inner::Ppo(_) => "ppo",
            Inner::Sdsac(_) => "sdsac",
            Inner::R2d2(_) => "r2d2",
            Inner::Maddpg(_) => "maddpg",
            Inner::Mappo(_) => "mappo",
        }
    }
}

fn steps_of(inner: &Inner) -> u64 {
    match inner {
        Inner::Ga(t) => t.steps,
        Inner::Cmaes(t) => t.steps,
        Inner::Neat(t) => t.steps,
        Inner::Ppo(t) => t.steps,
        Inner::Sdsac(t) => t.steps,
        Inner::R2d2(t) => t.steps,
        Inner::Maddpg(t) => t.steps,
        Inner::Mappo(t) => t.steps,
    }
}

fn done_of(inner: &Inner) -> bool {
    match inner {
        Inner::Ga(t) => t.done(),
        Inner::Cmaes(t) => t.done(),
        Inner::Neat(t) => t.done(),
        Inner::Ppo(t) => t.done(),
        Inner::Sdsac(t) => t.done(),
        Inner::R2d2(t) => t.done(),
        Inner::Maddpg(t) => t.done(),
        Inner::Mappo(t) => t.done(),
    }
}

fn stats_of(inner: &mut Inner) -> serde_json::Value {
    match inner {
        Inner::Ga(t) => t.stats(),
        Inner::Cmaes(t) => t.stats(),
        Inner::Neat(t) => t.stats(),
        Inner::Ppo(t) => t.stats(),
        Inner::Sdsac(t) => t.stats(),
        Inner::R2d2(t) => t.stats(),
        Inner::Maddpg(t) => t.stats(),
        Inner::Mappo(t) => t.stats(),
    }
}

fn snapshot_of(inner: &mut Inner, name: &str) -> PolicySnapshot {
    match inner {
        Inner::Ga(t) => t.snapshot_best(name),
        Inner::Cmaes(t) => t.snapshot_best(name),
        Inner::Neat(t) => t.snapshot_best(name),
        Inner::Ppo(t) => t.snapshot_best(name),
        Inner::Sdsac(t) => t.snapshot_best(name),
        Inner::R2d2(t) => t.snapshot_best(name),
        Inner::Maddpg(t) => t.snapshot_best(name),
        Inner::Mappo(t) => t.snapshot_best(name),
    }
}

fn tick_inner(inner: &mut Inner, budget: u64) {
    match inner {
        Inner::Ga(t) => {
            let target = t.gen + budget.div_ceil(60_000).max(1) as u32;
            while !t.done() && t.gen < target {
                t.step_gen();
            }
        }
        Inner::Cmaes(t) => {
            let target = t.gen + budget.div_ceil(120_000).max(1) as u32;
            while !t.done() && t.gen < target {
                t.step_gen();
            }
        }
        Inner::Neat(t) => {
            let target = t.gen + budget.div_ceil(120_000).max(1) as u32;
            while !t.done() && t.gen < target {
                t.step_gen();
            }
        }
        Inner::Ppo(t) => {
            t.tick(budget);
        }
        Inner::Sdsac(t) => {
            t.tick(budget);
        }
        Inner::R2d2(t) => {
            t.tick(budget);
        }
        Inner::Maddpg(t) => {
            t.tick(budget);
        }
        Inner::Mappo(t) => {
            t.tick(budget);
        }
    }
}

#[wasm_bindgen]
impl TrainerHandle {
    /// `cfg` is an object: {steps?, gens?} — overrides defaults.
    #[wasm_bindgen(constructor)]
    pub fn new(algo: &str, steps: f64, seed: f64) -> Result<TrainerHandle, JsValue> {
        let steps = steps as u64;
        let seed = seed as u64;
        let game = GameConfig::default();
        let script = tank_algo::common::RefKind::Script;
        let random = tank_algo::common::RefKind::Random;
        let inner = match algo {
            "ga" => {
                let mut c = tank_algo::ga::GaConfig::default();
                c.total_gens = if steps > 0 { (steps / 60_000).max(8) as u32 } else { c.total_gens };
                c.seed = seed;
                Inner::Ga(tank_algo::ga::GaTrainer::new(c, game, tank_algo::common::EvoPool::default()))
            }
            "cmaes" => {
                let mut c = tank_algo::cmaes::CmaesConfig::default();
                if steps > 0 { c.total_gens = (steps / 120_000).max(8) as u32; }
                c.seed = seed;
                let pool = tank_algo::common::EvoPool {
                    refs: vec![script, random],
                };
                Inner::Cmaes(tank_algo::cmaes::CmaesTrainer::new(c, game, pool))
            }
            "neat" => {
                let mut c = tank_algo::neat::NeatConfig::default();
                if steps > 0 { c.total_gens = (steps / 120_000).max(8) as u32; }
                c.seed = seed;
                let pool = tank_algo::common::EvoPool {
                    refs: vec![script, random],
                };
                Inner::Neat(tank_algo::neat::NeatTrainer::new(c, game, pool))
            }
            "ppo" => {
                let mut c = tank_algo::ppo::PpoConfig::default();
                if steps > 0 { c.total_steps = steps; }
                c.seed = seed;
                Inner::Ppo(tank_algo::ppo::PpoTrainer::new(c, game))
            }
            "sdsac" => {
                let mut c = tank_algo::sdsac::SdsacConfig::default();
                if steps > 0 { c.total_steps = steps; }
                c.seed = seed;
                Inner::Sdsac(tank_algo::sdsac::SdsacTrainer::new(c, game))
            }
            "r2d2" => {
                let mut c = tank_algo::r2d2::R2d2Config::default();
                if steps > 0 { c.total_steps = steps; }
                c.seed = seed;
                Inner::R2d2(tank_algo::r2d2::R2d2Trainer::new(c, game))
            }
            "r2d2flat" => {
                let mut c = tank_algo::r2d2::R2d2Config::default();
                c.memory = false;
                if steps > 0 { c.total_steps = steps; }
                c.seed = seed;
                Inner::R2d2(tank_algo::r2d2::R2d2Trainer::new(c, game))
            }
            "maddpg" => {
                let mut c = tank_algo::maddpg::MaddpgConfig::default();
                if steps > 0 { c.total_steps = steps; }
                c.seed = seed;
                Inner::Maddpg(tank_algo::maddpg::MaddpgTrainer::new(c, game))
            }
            "mappo" => {
                let mut c = tank_algo::mappo::MappoConfig::default();
                if steps > 0 { c.total_steps = steps; }
                c.seed = seed;
                Inner::Mappo(tank_algo::mappo::MappoTrainer::new(c, game))
            }
            other => return Err(JsValue::from_str(&format!("unknown algo {other}"))),
        };
        Ok(TrainerHandle { inner, total: 0 })
    }

    /// Train for roughly `budget` env steps (clamped internally); returns a
    /// progress JSON string.
    pub fn tick(&mut self, budget: f64) -> String {
        let budget = budget as u64;
        tick_inner(&mut self.inner, budget);
        let s = steps_of(&self.inner);
        let stats = stats_of(&mut self.inner);
        let out = json!({
            "algo": self.inner.tag(),
            "steps": s,
            "done": done_of(&self.inner),
            "stats": stats,
        });
        out.to_string()
    }

    pub fn done(&self) -> bool {
        done_of(&self.inner)
    }

    /// Checkpoint as a PolicySnapshot JSON string.
    pub fn snapshot(&mut self, name: &str) -> String {
        serde_json::to_string(&snapshot_of(&mut self.inner, name)).unwrap()
    }
}

// ------------------------------------------------------------------ league

/// snapshots: JSON array of {name, ...PolicySnapshot}; mode "1v1"|"2v2".
#[wasm_bindgen]
pub fn league(snapshots: &str, mode: &str, games_per_pair: u32, base_seed: f64) -> Result<String, JsValue> {
        let base_seed = base_seed as u64;
    let v: serde_json::Value = serde_json::from_str(snapshots).map_err(|e| e.to_string())?;
    let arr = v.as_array().ok_or("expected array")?;
    let mode = parse_mode(mode);
    let mut teams: Vec<LeagueTeam> = Vec::new();
    for item in arr {
        let name = item.get("name").and_then(|n| n.as_str()).unwrap_or("?").to_string();
        let snap: PolicySnapshot = serde_json::from_value(item.clone()).map_err(|e| e.to_string())?;
        let tpt = mode.tanks_per_team();
        let factories: Vec<Box<dyn Fn() -> Box<dyn Policy> + Send>> = (0..tpt)
            .map(|slot| {
                let snap = snap.clone();
                Box::new(move || load_policy_slot(&snap, slot).unwrap_or_else(|_| Box::new(tank_algo::rules::ScriptPolicy::new()))) as Box<dyn Fn() -> Box<dyn Policy> + Send>
            })
            .collect();
        teams.push(LeagueTeam { name, make: factories });
    }
    let res = round_robin(&teams, games_per_pair, &[0, 1, 2], base_seed, GameConfig::default());
    let n = res.names.len();
    let out = json!({
        "names": res.names,
        "winrate": res.winrate,
        "fingerprints": res.fp,
        "fpLabels": FP_LABELS,
        "fpDim": FP_DIM,
        "cosine": res.cosine_m,
        "games": games_per_pair,
        "rows": (0..n).map(|i| json!({
            "name": res.names[i],
            "wr": (0..n).map(|j| if i == j { -1.0f32 } else { res.winrate[i][j] }).collect::<Vec<f32>>(),
            "fp": res.fp[i].to_vec(),
            "cos": res.cosine_m[i].to_vec(),
        })).collect::<Vec<_>>(),
    });
    Ok(out.to_string())
}

/// Quick evaluation of one snapshot vs the script (single mode 1v1/2v2).
#[wasm_bindgen]
pub fn eval_vs_script(snapshot: &str, games: u32, seed: f64) -> Result<f32, JsValue> {
        let seed = seed as u64;
    let snap: PolicySnapshot = serde_json::from_str(snapshot).map_err(|e| e.to_string())?;
    let two = snap.mode == "2v2";
    if two {
        Ok(tank_algo::common::quick_eval_vs_script_team(&snap, games, seed, &GameConfig::default()))
    } else {
        Ok(tank_algo::common::quick_eval_vs_script(&snap, games, seed, &GameConfig::default()))
    }
}
