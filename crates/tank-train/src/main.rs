//! tank-train: headless training + evaluation pipeline.
//!
//!   tank-train train <algo>   train one algorithm, save trained/<algo>.json
//!   tank-train eval           round-robin leagues + fingerprints + report
//!   tank-train all            sequential everything (smoke use)
//!
//! Real pipeline runs use scripts/train_all.sh (parallel, GA first so its
//! champion feeds the NEAT / CMA-ES pools).

mod eval;

use eval::Snap;
use std::time::Instant;

fn load_snap(path: &str) -> Option<Snap> {
    let txt = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&txt).ok()
}

fn save_snap(snap: &Snap, key: &str) {
    let dir = "trained";
    std::fs::create_dir_all(dir).unwrap();
    let path = format!("{}/{}.json", dir, key);
    let json = serde_json::to_string_pretty(snap).unwrap();
    std::fs::write(&path, json).unwrap();
    println!("saved {}", path);
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect()
}

fn ga_champ_path() -> String {
    "trained/GA-基线.json".into()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");
    match cmd {
        "train" => {
            let algo = args.get(2).map(String::as_str).unwrap_or("");
            let steps_override = args.get(3).and_then(|s| s.parse::<u64>().ok());
            let seed_override = args.get(4).and_then(|s| s.parse::<u64>().ok());
            train_one(algo, steps_override, seed_override);
        }
        "eval" => {
            eval::run_eval();
        }
        "all" => {
            // sequential smoke version of the full pipeline
            for a in ["ga", "cmaes", "neat", "ppo", "sdsac", "r2d2", "r2d2flat", "maddpg", "mappo"] {
                train_one(a, None, None);
            }
            eval::run_eval();
        }
        "help" | _ => {
            println!("usage: tank-train train <algo> [steps] | eval | all");
            println!("algos: ga cmaes neat ppo sdsac r2d2 r2d2flat maddpg mappo");
        }
    }
}

fn train_one(algo: &str, steps_override: Option<u64>, seed_override: Option<u64>) {
    let t0 = Instant::now();
    println!("=== training {} ===", algo);
    match algo {
        "ga" => {
            let mut cfg = tank_algo::ga::GaConfig::default();
            cfg.total_gens = 150;
            if let Some(sd) = seed_override { cfg.seed = sd; }
            let mut t = tank_algo::ga::GaTrainer::new(
                cfg,
                Default::default(),
                tank_algo::common::EvoPool::default(),
            );
            while !t.done() {
                t.step_gen();
                if t.gen % 25 == 0 {
                    println!("[ga] gen {} best {:.0}", t.gen, t.hist.last().unwrap()["best"].as_f64().unwrap_or(0.0));
                }
            }
            println!("[ga] done: {:?}", t.stats());
            let snap = t.snapshot_best("GA-基线");
            save_snap(&snap, "ga");
        }
        "cmaes" => {
            let mut cfg = tank_algo::cmaes::CmaesConfig::default();
            cfg.total_gens = 250;
            // pool: script + random + GA champion
            let pool = tank_algo::common::EvoPool {
                refs: vec![
                    tank_algo::common::RefKind::Script,
                    tank_algo::common::RefKind::Random,
                    load_snap(&ga_champ_path())
                        .map(tank_algo::common::RefKind::Snapshot)
                        .unwrap_or(tank_algo::common::RefKind::None),
                ],
            };
            if let Some(sd) = seed_override { cfg.seed = sd; }
            let mut t = tank_algo::cmaes::CmaesTrainer::new(cfg, Default::default(), pool);
            while !t.done() {
                t.step_gen();
                if t.gen % 50 == 0 {
                    println!("[cmaes] gen {} sigma {:.4}", t.gen, t.core.sigma);
                }
            }
            println!("[cmaes] done: {:?}", t.stats());
            let snap = t.snapshot_best("CMA-ES");
            save_snap(&snap, "cmaes");
        }
        "neat" => {
            let mut cfg = tank_algo::neat::NeatConfig::default();
            cfg.total_gens = 100;
            let pool = tank_algo::common::EvoPool {
                refs: vec![
                    tank_algo::common::RefKind::Script,
                    tank_algo::common::RefKind::Random,
                    load_snap(&ga_champ_path())
                        .map(tank_algo::common::RefKind::Snapshot)
                        .unwrap_or(tank_algo::common::RefKind::None),
                ],
            };
            if let Some(sd) = seed_override { cfg.seed = sd; }
            let mut t = tank_algo::neat::NeatTrainer::new(cfg, Default::default(), pool);
            while !t.done() {
                t.step_gen();
                if t.gen % 20 == 0 {
                    println!("[neat] gen {} species {} best {:.0}", t.gen, t.species.len(), t.hist.last().unwrap()["best"].as_f64().unwrap_or(0.0));
                }
            }
            println!("[neat] done: {:?}", t.stats());
            let snap = t.snapshot_best("NEAT");
            save_snap(&snap, "neat");
        }
        "ppo" => {
            let mut cfg = tank_algo::ppo::PpoConfig::default();
            if let Some(s) = steps_override {
                cfg.total_steps = s;
            }
            if let Some(sd) = seed_override { cfg.seed = sd; }
            let mut t = tank_algo::ppo::PpoTrainer::new(cfg, Default::default());
            if let Some(ga) = load_snap(&ga_champ_path()) {
                t.sp.extra = Some(ga);
            }
            let mut next_report = 1_000_000u64;
            while !t.done() {
                t.tick(50_000);
                if t.steps >= next_report {
                    println!("[ppo] {}k steps: {:?}", t.steps / 1000, t.stats());
                    next_report += 1_000_000;
                }
            }
            println!("[ppo] done: {:?}", t.stats());
            let snap = t.snapshot_best("PPO");
            save_snap(&snap, "ppo");
        }
        "sdsac" => {
            let mut cfg = tank_algo::sdsac::SdsacConfig::default();
            if let Some(s) = steps_override {
                cfg.total_steps = s;
            }
            if let Some(sd) = seed_override { cfg.seed = sd; }
            let mut t = tank_algo::sdsac::SdsacTrainer::new(cfg, Default::default());
            if let Some(ga) = load_snap(&ga_champ_path()) {
                t.sp.extra = Some(ga);
            }
            let mut next_report = 200_000u64;
            while !t.done() {
                t.tick(50_000);
                if t.steps >= next_report {
                    println!("[sdsac] {}k: {:?}", t.steps / 1000, t.stats());
                    next_report += 200_000;
                }
            }
            println!("[sdsac] done: {:?}", t.stats());
            let snap = t.snapshot_best("SDSAC");
            save_snap(&snap, "sdsac");
        }
        "r2d2" | "r2d2flat" => {
            let memory = algo == "r2d2";
            let mut cfg = tank_algo::r2d2::R2d2Config {
                memory,
                ..Default::default()
            };
            if let Some(s) = steps_override {
                cfg.total_steps = s;
            }
            let name = if memory { "R2D2" } else { "R2D2-Flat" };
            if let Some(sd) = seed_override { cfg.seed = sd; }
            let mut t = tank_algo::r2d2::R2d2Trainer::new(cfg, Default::default());
            if algo == "r2d2" {
                if let Some(ga) = load_snap(&ga_champ_path()) {
                    t.sp.extra = Some(ga);
                }
            }
            let mut next_report = 150_000u64;
            while !t.done() {
                t.tick(50_000);
                if t.steps >= next_report {
                    println!("[{}] {}k: {:?}", algo, t.steps / 1000, t.stats());
                    next_report += 150_000;
                }
            }
            println!("[{}] done: {:?}", algo, t.stats());
            let snap = t.snapshot_best(name);
            save_snap(&snap, algo);
        }
        "maddpg" => {
            let mut cfg = tank_algo::maddpg::MaddpgConfig::default();
            if let Some(s) = steps_override {
                cfg.total_steps = s;
            }
            if let Some(sd) = seed_override { cfg.seed = sd; }
            let mut t = tank_algo::maddpg::MaddpgTrainer::new(cfg, Default::default());
            let mut next_report = 200_000u64;
            while !t.done() {
                t.tick(50_000);
                if t.steps >= next_report {
                    println!("[maddpg] {}k: {:?}", t.steps / 1000, t.stats());
                    next_report += 200_000;
                }
            }
            println!("[maddpg] done: {:?}", t.stats());
            let snap = t.snapshot_best("MADDPG");
            save_snap(&snap, "maddpg");
        }
        "mappo" => {
            let mut cfg = tank_algo::mappo::MappoConfig::default();
            if let Some(s) = steps_override {
                cfg.total_steps = s;
            }
            if let Some(sd) = seed_override { cfg.seed = sd; }
            let mut t = tank_algo::mappo::MappoTrainer::new(cfg, Default::default());
            let mut next_report = 200_000u64;
            while !t.done() {
                t.tick(50_000);
                if t.steps >= next_report {
                    println!("[mappo] {}k: {:?}", t.steps / 1000, t.stats());
                    next_report += 200_000;
                }
            }
            println!("[mappo] done: {:?}", t.stats());
            let snap = t.snapshot_best("MAPPO");
            save_snap(&snap, "mappo");
        }
        other => println!("unknown algo {other}"),
    }
    println!("=== {} done in {:.1}s ===", algo, t0.elapsed().as_secs_f32());
}
