//! Match runner and round-robin league with behavior fingerprints.

use crate::config::{FP_DIM, GameConfig, Mode};
use crate::policy::Policy;
use crate::rng::Rng;
use crate::sim::MatchSim;
use crate::stats::{cosine, mean_fps};

pub struct MatchResult {
    pub steps: u32,
    /// winning team index (None = draw)
    pub winner: Option<u8>,
    /// summed reward per team
    pub score: [f32; 2],
    /// per-tank fingerprints, in tank order (team0 first)
    pub fps: Vec<[f32; FP_DIM]>,
}

/// Run one full episode. `team0`/`team1` hold one policy per tank.
/// Evaluation mode: `stochastic=false` (argmax) but RandomPolicy still
/// samples from its episode-seeded RNG.
pub fn play_match(
    team0: &mut [Box<dyn Policy>],
    team1: &mut [Box<dyn Policy>],
    map_idx: usize,
    seed: u64,
    cfg: GameConfig,
) -> MatchResult {
    let mode = if team0.len() == 1 { Mode::Duel1v1 } else { Mode::Team2v2 };
    let mut sim = MatchSim::new(mode, map_idx, cfg);
    let mut all: Vec<&mut Box<dyn Policy>> = Vec::new();
    for p in team0.iter_mut() {
        all.push(p);
    }
    for p in team1.iter_mut() {
        all.push(p);
    }
    for (i, p) in all.iter_mut().enumerate() {
        p.reset(Rng::mix_seed(&[seed, i as u64, 0xA11CE]));
    }
    while !sim.done {
        let mut actions = Vec::with_capacity(all.len());
        for i in 0..all.len() {
            let obs = sim.obs(i);
            // seeded sampling: matches each policy's natural operating mode
            // (stochastic policies sample; deterministic ones ignore it)
            actions.push(all[i].act(&obs, true));
        }
        sim.act(&actions);
    }
    let score = [
        (0..team0.len()).map(|i| sim.rewards[i]).sum(),
        (team0.len()..sim.tanks.len()).map(|i| sim.rewards[i]).sum(),
    ];
    MatchResult {
        steps: sim.step,
        winner: sim.winner,
        score,
        fps: sim.fps.clone(),
    }
}

/// One league participant: controls a whole team (1 or 2 tanks).
pub struct LeagueTeam {
    pub name: String,
    /// factory per slot; called fresh for every match
    pub make: Vec<Box<dyn Fn() -> Box<dyn Policy> + Send>>,
}

#[derive(Clone, Default, Debug)]
pub struct PairStat {
    pub wins: u32,  // wins of entry i (row) against entry j (col)
    pub losses: u32,
    pub draws: u32,
    pub games: u32,
    pub score: f32, // mean score diff from i's perspective
}

#[derive(Clone, Debug)]
pub struct LeagueResult {
    pub names: Vec<String>,
    /// pair[i][j]: i as row, j as col; diagonal empty.
    pub pair: Vec<Vec<PairStat>>,
    /// winrate[i][j] = (wins + 0.5·draws) / games; winrate[i][i] = 0
    pub winrate: Vec<Vec<f32>>,
    /// averaged fingerprint per entry
    pub fp: Vec<[f32; FP_DIM]>,
    /// cosine similarity matrix of fingerprints
    pub cosine_m: Vec<Vec<f32>>,
    pub games_per_pair: u32,
}

pub fn round_robin(
    teams: &[LeagueTeam],
    games_per_pair: u32,
    map_rotation: &[usize],
    base_seed: u64,
    cfg: GameConfig,
) -> LeagueResult {
    let n = teams.len();
    let mcount = map_rotation.len().max(1);
    let mut pair = vec![vec![PairStat::default(); n]; n];
    let mut fp_acc: Vec<Vec<[f32; FP_DIM]>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            for g in 0..games_per_pair {
                let i_as_t0 = g % 2 == 0;
                let a = if i_as_t0 { i } else { j };
                let b = if i_as_t0 { j } else { i };
                let mut t0: Vec<Box<dyn Policy>> = teams[a].make.iter().map(|f| f()).collect();
                let mut t1: Vec<Box<dyn Policy>> = teams[b].make.iter().map(|f| f()).collect();
                let map_idx = map_rotation[(g as usize) % mcount];
                let seed = Rng::mix_seed(&[base_seed, i as u64, j as u64, g as u64]);
                let res = play_match(&mut t0, &mut t1, map_idx, seed, cfg);
                // record from i's perspective
                let (iw, il, id) = match res.winner {
                    Some(w) => {
                        let i_won = (w == 0) == i_as_t0;
                        if i_won { (1, 0, 0) } else { (0, 1, 0) }
                    }
                    None => (0, 0, 1),
                };
                let p = &mut pair[i][j];
                p.wins += iw;
                p.losses += il;
                p.draws += id;
                p.games += 1;
                let i_score = if i_as_t0 { res.score[0] } else { res.score[1] };
                let j_score = if i_as_t0 { res.score[1] } else { res.score[0] };
                p.score += i_score - j_score;
                // fingerprints: tanks of i (1 or 2) then tanks of j
                let per = res.fps.len() / 2;
                for (k, f) in res.fps.iter().take(per).enumerate() {
                    let _ = k;
                    fp_acc[i].push(*f);
                }
                for f in res.fps.iter().skip(per) {
                    fp_acc[j].push(*f);
                }
            }
        }
    }
    let mut winrate = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let p = if i < j { &pair[i][j] } else { &pair[j][i] };
            // p is stored from row-min perspective; mirror for j<i
            let (w, d, g) = if i < j {
                (p.wins, p.draws, p.games)
            } else {
                (p.losses, p.draws, p.games)
            };
            winrate[i][j] = if g > 0 { (w as f32 + 0.5 * d as f32) / g as f32 } else { 0.0 };
        }
    }
    for i in 0..n {
        for j in 0..n {
            if i < j {
                pair[j][i].wins = pair[i][j].losses;
                pair[j][i].losses = pair[i][j].wins;
                pair[j][i].draws = pair[i][j].draws;
                pair[j][i].games = pair[i][j].games;
                pair[j][i].score = -pair[i][j].score;
            }
        }
    }
    let fp: Vec<[f32; FP_DIM]> = fp_acc.iter().map(|v| mean_fps(v)).collect();
    let mut cosine_m = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            cosine_m[i][j] = cosine(&fp[i], &fp[j]);
        }
    }
    LeagueResult {
        names: teams.iter().map(|t| t.name.clone()).collect(),
        pair,
        winrate,
        fp,
        cosine_m,
        games_per_pair,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::RandomPolicy;

    fn mk(name: &str) -> LeagueTeam {
        LeagueTeam {
            name: name.to_string(),
            make: vec![Box::new(|| Box::new(RandomPolicy::new()))],
        }
    }

    #[test]
    fn round_robin_smoke() {
        let teams = vec![mk("a"), mk("b"), mk("c")];
        let res = round_robin(&teams, 4, &[0, 1, 2], 123, GameConfig::default());
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    assert_eq!(res.pair[i][j].games, 4);
                    let wr = res.winrate[i][j];
                    assert!((0.0..=1.0).contains(&wr));
                }
            }
            assert!((res.cosine_m[i][i] - 1.0).abs() < 1e-6);
        }
        // transitivity of counts: wins[i][j]+wins[j][i]+draws = 4
        for i in 0..3 {
            for j in (i + 1)..3 {
                assert_eq!(res.pair[i][j].wins + res.pair[i][j].losses + res.pair[i][j].draws, 4);
            }
        }
    }
}
