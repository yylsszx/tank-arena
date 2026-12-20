//! Evaluation: round-robin leagues, behavior fingerprints, validation checks.

use serde_json::json;
use std::time::{SystemTime, UNIX_EPOCH};
use tank_algo::policy::{league_team, load_policy, PolicySnapshot};
use tank_core::config::{FP_DIM, GameConfig, Mode};
use tank_core::league::{round_robin, LeagueResult};
use tank_core::policy::RandomPolicy;
use tank_core::stats::FP_LABELS;

pub type Snap = PolicySnapshot;

pub fn script_snap() -> Snap {
    Snap::script()
}

pub fn random_snap() -> Snap {
    Snap::random()
}

fn load_named(dir: &str, file: &str, name: &str) -> Option<Snap> {
    let txt = std::fs::read_to_string(format!("{dir}/{file}")).ok()?;
    let mut s: Snap = serde_json::from_str(&txt).ok()?;
    s.name = name.to_string();
    Some(s)
}

pub struct LeagueBundle {
    pub result: LeagueResult,
    pub games: u32,
}

pub fn run_1v1(games_per_pair: u32) -> LeagueBundle {
    let cfg = GameConfig::default();
    let entries: Vec<(String, Snap)> = vec![
        ("PPO", load_named("trained", "ppo.json", "PPO")),
        ("NEAT", load_named("trained", "neat.json", "NEAT")),
        ("GA-基线", load_named("trained", "ga.json", "GA-基线")),
        ("SDSAC", load_named("trained", "sdsac.json", "SDSAC")),
        ("R2D2", load_named("trained", "r2d2.json", "R2D2")),
        ("R2D2-Flat", load_named("trained", "r2d2flat.json", "R2D2-Flat")),
        ("CMA-ES", load_named("trained", "cmaes.json", "CMA-ES")),
        ("规则脚本", Some(script_snap())),
        ("随机", Some(random_snap())),
    ]
    .into_iter()
    .filter_map(|(n, s)| s.map(|s| (n.to_string(), s)))
    .collect();
    let teams: Vec<tank_core::league::LeagueTeam> = entries
        .iter()
        .map(|(n, s)| league_team(n, s, 1))
        .collect();
    let result = round_robin(&teams, games_per_pair, &[0, 1, 2], 20261220, cfg);
    LeagueBundle { result, games: games_per_pair }
}

pub fn run_2v2(games_per_pair: u32) -> LeagueBundle {
    let cfg = GameConfig::default();
    let singles: Vec<(&str, &str, &str)> = vec![
        ("PPO-双人", "ppo.json", "PPO"),
        ("NEAT-双人", "neat.json", "NEAT"),
        ("GA-双人", "ga.json", "GA-基线"),
        ("SDSAC-双人", "sdsac.json", "SDSAC"),
        ("R2D2-双人", "r2d2.json", "R2D2"),
        ("CMA-ES-双人", "cmaes.json", "CMA-ES"),
    ];
    let mut entries: Vec<(String, Snap)> = vec![
        ("MADDPG", load_named("trained", "maddpg.json", "MADDPG")),
        ("MAPPO", load_named("trained", "mappo.json", "MAPPO")),
        ("规则脚本-队", Some(script_snap())),
        ("随机-队", Some(random_snap())),
    ]
    .into_iter()
    .filter_map(|(n, s)| s.map(|s| (n.to_string(), s)))
    .collect();
    for (label, file, inner) in singles {
        if let Some(mut s) = load_named("trained", file, inner) {
            s.mode = "2v2".into();
            entries.push((label.to_string(), s));
        }
    }
    let teams: Vec<tank_core::league::LeagueTeam> = entries
        .iter()
        .map(|(n, s)| league_team(n, s, 2))
        .collect();
    let result = round_robin(&teams, games_per_pair, &[0, 1, 2], 777001, cfg);
    LeagueBundle { result, games: games_per_pair }
}

fn matrix_json(res: &LeagueResult) -> serde_json::Value {
    let n = res.names.len();
    let rows: Vec<serde_json::Value> = (0..n)
        .map(|i| {
            json!({
                "name": res.names[i],
                "wr": (0..n).map(|j| if i == j { f32::NAN } else { res.winrate[i][j] }).collect::<Vec<f32>>(),
                "fp": res.fp[i].to_vec(),
                "cos": res.cosine_m[i].to_vec(),
            })
        })
        .collect();
    json!({
        "names": res.names,
        "winrate": res.winrate,
        "pair_counts": (0..res.pair.len()).map(|i| (0..res.pair.len()).map(|j| json!({"w": res.pair[i][j].wins, "l": res.pair[i][j].losses, "d": res.pair[i][j].draws, "g": res.pair[i][j].games})).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "fingerprints": res.fp,
        "fp_labels": FP_LABELS,
        "cosine": res.cosine_m,
        "rows": rows,
    })
}

fn check(name: &str, target: &str, actual: String, pass: bool) -> serde_json::Value {
    json!({ "check": name, "target": target, "actual": actual, "pass": pass })
}

pub fn run_eval() {
    let t0 = std::time::Instant::now();
    println!("=== 1v1 league (24 games/pair) ===");
    let l1 = run_1v1(24);
    println!("=== 2v2 league (24 games/pair) ===");
    let l2 = run_2v2(24);
    let mut checks: Vec<serde_json::Value> = Vec::new();
    let names = &l1.result.names;
    let idx = |n: &str| names.iter().position(|x| x == n);
    // pairwise fingerprint cosine (learned 1v1 policies only)
    {
        let learned = ["PPO", "NEAT", "GA-基线", "SDSAC", "R2D2", "CMA-ES"];
        let mut worst = 0.0f32;
        'outer: for (a, i) in learned.iter().filter_map(|n| idx(n).map(|i| (n, i))) {
            for (b, j) in learned.iter().filter_map(|n| idx(n).map(|i| (n, i))) {
                if a >= b { continue; }
                let c = l1.result.cosine_m[i][j];
                if c > worst { worst = c; }
                if c >= 0.85 {
                    checks.push(check(
                        "指纹余弦相似度 < 0.85",
                        "任意两方案 < 0.85",
                        format!("{a} vs {b}: {c:.3}"),
                        false,
                    ));
                    continue 'outer;
                }
            }
        }
        checks.push(check(
            "指纹余弦相似度 < 0.85",
            "任意两方案 < 0.85",
            format!("最大值 {worst:.3}"),
            worst < 0.85,
        ));
    }
    // vs GA > 70%
    for n in ["PPO", "NEAT", "SDSAC", "R2D2", "CMA-ES"] {
        if let (Some(i), Some(g)) = (idx(n), idx("GA-基线")) {
            let wr = l1.result.winrate[i][g];
            checks.push(check(
                &format!("{n} 对 GA 基线胜率 > 70%"),
                "> 70%",
                format!("{:.1}%", wr * 100.0),
                wr > 0.70,
            ));
        }
    }
    // PPO vs script
    if let (Some(i), Some(s)) = (idx("PPO"), idx("规则脚本")) {
        let wr = l1.result.winrate[i][s];
        checks.push(check("PPO 对规则脚本胜率 > 90%", "> 90%", format!("{:.1}%", wr * 100.0), wr > 0.90));
    }
    // NEAT vs GA
    if let (Some(i), Some(g)) = (idx("NEAT"), idx("GA-基线")) {
        let wr = l1.result.winrate[i][g];
        checks.push(check("NEAT 对 GA 胜率 > 60%", "> 60%", format!("{:.1}%", wr * 100.0), wr > 0.60));
    }
    // SDSAC vs PPO + cover
    if let (Some(i), Some(p)) = (idx("SDSAC"), idx("PPO")) {
        let wr = l1.result.winrate[i][p];
        checks.push(check("SDSAC 对 PPO 胜率 > 40%", "> 40%", format!("{:.1}%", wr * 100.0), wr > 0.40));
    }
    if let (Some(i), Some(p)) = (idx("SDSAC"), idx("PPO")) {
        let ci = l1.result.fp[i][5];
        let cp = l1.result.fp[p][5];
        checks.push(check(
            "SDSAC 掩体利用率 > PPO",
            "cover(SDSAC) > cover(PPO)",
            format!("{:.3} vs {:.3}", ci, cp),
            ci > cp,
        ));
    }
    // R2D2 vs flat
    if let (Some(i), Some(f)) = (idx("R2D2"), idx("R2D2-Flat")) {
        let wr = l1.result.winrate[i][f];
        checks.push(check("R2D2 对无记忆 DQN 胜率 > 60%", "> 60%", format!("{:.1}%", wr * 100.0), wr > 0.60));
    }
    // R2D2 reload-distance behavior observable
    if let Some(i) = idx("R2D2") {
        let rd = l1.result.fp[i][8];
        checks.push(check("R2D2 装填期距离控制可观测", "reload_keep 明显 > 0", format!("{:.3}", rd), rd > 0.05));
    }
    // GA early vs random (from its saved hist in meta)
    if let Ok(txt) = std::fs::read_to_string("trained/ga.json") {
        if let Ok(s) = serde_json::from_str::<Snap>(&txt) {
            let hist = s.meta.get("hist").cloned().unwrap_or(json!([]));
            if let Some(h10) = hist.as_array().and_then(|a| a.get(9)) {
                let wr = h10.get("vs_random").and_then(|v| v.as_f64()).unwrap_or(0.0);
                checks.push(check("GA 10 代内对随机策略胜率 > 80%", "> 80%", format!("{:.0}%", wr * 100.0), wr > 0.80));
            }
        }
    }
    // CMA-ES between GA and NEAT (vs script as common reference)
    if let (Some(g), Some(c), Some(nt)) = (idx("GA-基线"), idx("CMA-ES"), idx("NEAT")) {
        if let Some(s) = idx("规则脚本") {
            let wg = l1.result.winrate[g][s];
            let wc = l1.result.winrate[c][s];
            let wn = l1.result.winrate[nt][s];
            checks.push(check(
                "CMA-ES 收敛水平介于 GA 与 NEAT 之间",
                "wr(GA) ≤ wr(CMA) ≤ wr(NEAT) (对脚本)",
                format!("GA {:.0}% / CMA {:.0}% / NEAT {:.0}%", wg * 100.0, wc * 100.0, wn * 100.0),
                wg <= wc + 0.02 && wc <= wn + 0.02,
            ));
        }
    }
    // 2v2 checks
    {
        let n2 = &l2.result.names;
        let idx2 = |n: &str| n2.iter().position(|x| x == n);
        if let (Some(m), Some(p)) = (idx2("MADDPG"), idx2("PPO-双人")) {
            let wr = l2.result.winrate[m][p];
            checks.push(check("MADDPG 对独立 PPO 队伍胜率 > 55%", "> 55%", format!("{:.1}%", wr * 100.0), wr > 0.55));
        }
        if let (Some(m), Some(s)) = (idx2("MAPPO"), idx2("规则脚本-队")) {
            let wr = l2.result.winrate[m][s];
            checks.push(check("MAPPO 2v2 对脚本队任务完成率 > 80%", "> 80%", format!("{:.1}%", wr * 100.0), wr > 0.80));
        }
        // role differentiation from mappo meta
        if let Ok(txt) = std::fs::read_to_string("trained/mappo.json") {
            if let Ok(s) = serde_json::from_str::<Snap>(&txt) {
                if let Some(role) = s.meta.get("role") {
                    let fa = role.get("fire_asym").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let ma = role.get("move_asym").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    checks.push(check(
                        "MAPPO 角色分化可观测",
                        "fire/move asymmetry > 0.1",
                        format!("fire {fa:.2} / move {ma:.2}"),
                        fa > 0.1 || ma > 0.1,
                    ));
                }
            }
        }
    }
    // ---- print summary
    println!("\n===== 1v1 胜率矩阵 (行 vs 列) =====");
    print_matrix(&l1.result);
    println!("\n===== 1v1 指纹余弦 =====");
    print_cos(&l1.result);
    println!("\n===== 2v2 胜率矩阵 =====");
    print_matrix(&l2.result);
    println!("\n===== 验收检查 =====");
    for c in &checks {
        let pass = c["pass"].as_bool().unwrap_or(false);
        println!("{} {} — {} (目标 {})", if pass { "✔" } else { "✘" }, c["check"].as_str().unwrap_or(""), c["actual"].as_str().unwrap_or(""), c["target"].as_str().unwrap_or(""));
    }
    // ---- write report
    let report = json!({
        "generated": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        "games_per_pair": 24,
        "1v1": matrix_json(&l1.result),
        "2v2": matrix_json(&l2.result),
        "checks": checks,
    });
    std::fs::create_dir_all("trained").unwrap();
    std::fs::write("trained/report.json", serde_json::to_string_pretty(&report).unwrap()).unwrap();
    println!("\nreport written to trained/report.json ({:.1}s)", t0.elapsed().as_secs_f32());
}

fn print_matrix(res: &LeagueResult) {
    let n = res.names.len();
    print!("{:<14}", "");
    for name in &res.names {
        print!("{:>10}", name);
    }
    println!();
    for i in 0..n {
        print!("{:<14}", res.names[i]);
        for j in 0..n {
            if i == j {
                print!("{:>10}", "—");
            } else {
                print!("{:>9.0}%", res.winrate[i][j] * 100.0);
            }
        }
        println!();
    }
}

fn print_cos(res: &LeagueResult) {
    let n = res.names.len();
    for i in 0..n {
        for j in (i + 1)..n {
            println!("{:>12} vs {:<12} cos={:.3}", res.names[i], res.names[j], res.cosine_m[i][j]);
        }
    }
}
