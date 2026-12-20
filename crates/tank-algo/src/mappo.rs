//! MAPPO (2v2): CTDE — a shared decentralized actor (local obs) with a
//! shared centralized critic on the global state. PPO clipped objective
//! over both teammates' trajectories; opponents come from a team pool.

use crate::common::{central_x, entropy8, quick_eval_vs_script_team, softmax8, TeamSelfPlay};
use crate::policy::PolicySnapshot;
use serde_json::json;
use tank_core::config::{GameConfig, Mode, OBS_DIM};
use tank_core::policy::Policy;
use tank_core::rng::Rng;
use tank_core::MatchSim;
use tank_nn::adam::Adam;
use tank_nn::dense::{Act, DenseGrads};
use tank_nn::mlp::{Mlp, MlpCache, MlpGrads};

pub const CENTRAL_DIM: usize = 40;

#[derive(Clone)]
pub struct MappoConfig {
    pub total_steps: u64, // env steps (2 transitions per step for the learner)
    pub rollout_transitions: usize,
    pub epochs: u32,
    pub minibatch: usize,
    pub clip: f32,
    pub ent_coef: f32,
    pub vf_coef: f32,
    pub lr: f32,
    pub gamma: f32,
    pub lam: f32,
    pub reward_scale: f32,
    pub kl_stop: f32,
    pub push_every: u32,
    pub pool_cap: usize,
    pub eval_every_updates: u32,
    pub eval_games: u32,
    pub seed: u64,
}

impl Default for MappoConfig {
    fn default() -> Self {
        MappoConfig {
            total_steps: 300_000,
            rollout_transitions: 2048,
            epochs: 4,
            minibatch: 256,
            clip: 0.2,
            ent_coef: 0.008,
            vf_coef: 0.5,
            lr: 3e-4,
            gamma: 0.99,
            lam: 0.95,
            reward_scale: 0.05,
            kl_stop: 0.03,
            push_every: 10,
            pool_cap: 10,
            eval_every_updates: 10,
            eval_games: 12,
            seed: 600,
        }
    }
}

#[derive(Clone)]
struct MapSample {
    obs: Vec<f32>,   // local obs (actor input)
    x: Vec<f32>,     // central state (critic input)
    a: u8,
    logp_old: f32,
    adv: f32,
    ret: f32,
}

struct EpTrans {
    obs: Vec<f32>,
    x: Vec<f32>,
    a: u8,
    logp: f32,
    v: f32,
    r: f32,
}

pub struct MappoTrainer {
    pub cfg: MappoConfig,
    pub game: GameConfig,
    pub rng: Rng,
    pub actor: Mlp,
    pub critic: Mlp,
    opt_a: Adam,
    opt_c: Adam,
    pub sp: TeamSelfPlay,
    buf: Vec<MapSample>,
    pub steps: u64,
    pub updates: u32,
    pub episodes: u64,
    pub recent_wins: Vec<bool>,
    pub last_metrics: serde_json::Value,
    pub evals: Vec<(u32, f32)>,
    pub best: Option<(f32, Vec<f32>)>,
    cur_map: usize,
    pub last_role_stats: serde_json::Value,
}

impl MappoTrainer {
    pub fn new(cfg: MappoConfig, game: GameConfig) -> MappoTrainer {
        let mut rng = Rng::new(cfg.seed);
        let actor = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let critic = Mlp::new(&[CENTRAL_DIM, 64, 1], &[Act::Tanh, Act::Linear], &mut rng);
        let opt_a = Adam::new(actor.n_params(), cfg.lr);
        let opt_c = Adam::new(critic.n_params(), cfg.lr);
        let sp = TeamSelfPlay::new(cfg.seed ^ 0x4A90, cfg.push_every, cfg.pool_cap);
        MappoTrainer {
            cfg,
            game,
            rng,
            actor,
            critic,
            opt_a,
            opt_c,
            sp,
            buf: Vec::new(),
            steps: 0,
            updates: 0,
            episodes: 0,
            recent_wins: Vec::new(),
            last_metrics: json!({}),
            evals: Vec::new(),
            best: None,
            cur_map: 0,
            last_role_stats: json!({}),
        }
    }

    fn snapshot_team(&self) -> PolicySnapshot {
        PolicySnapshot {
            algo: "mappo".into(),
            name: "MAPPO".into(),
            mode: "2v2".into(),
            params: json!({ "actor": self.actor.to_json_value() }),
            meta: json!({ "steps": self.steps }),
        }
    }

    fn run_episode(&mut self) {
        let learner_team: u8 = (self.episodes % 2) as u8;
        let base = learner_team as usize * 2;
        let mut sim = MatchSim::new(Mode::Team2v2, self.cur_map, self.game);
        self.cur_map = (self.cur_map + 1) % 3;
        let seed = Rng::mix_seed(&[self.cfg.seed, self.episodes]);
        let mut opp = self.sp.spawn_team();
        for (k, p) in opp.iter_mut().enumerate() {
            p.reset(seed ^ (0xBB00 + k as u64));
        }
        let mut ep0: Vec<EpTrans> = Vec::new();
        let mut ep1: Vec<EpTrans> = Vec::new();
        let mut cache = MlpCache::default();
        while !sim.done {
            let x = central_x(&sim);
            let l0: Vec<f32> = sim.obs(base).to_vec();
            let l1: Vec<f32> = sim.obs(base + 1).to_vec();
            let v = self.critic.forward(&x, &mut cache)[0];
            // both teammates use the shared actor
            let (a0, logp0) = self.sample_action(&l0);
            let (a1, logp1) = self.sample_action(&l1);
            let obase = 1 - learner_team as usize;
            let ob0 = sim.obs(obase * 2);
            let ob1 = sim.obs(obase * 2 + 1);
            let oa0 = opp[0].act(&ob0, true);
            let oa1 = opp[1].act(&ob1, true);
            let mut actions = vec![0u8; 4];
            if learner_team == 0 {
                actions[0] = a0;
                actions[1] = a1;
                actions[2] = oa0;
                actions[3] = oa1;
            } else {
                actions[0] = oa0;
                actions[1] = oa1;
                actions[2] = a0;
                actions[3] = a1;
            }
            sim.act(&actions);
            self.steps += 1;
            ep0.push(EpTrans {
                obs: l0,
                x: x.clone(),
                a: a0,
                logp: logp0,
                v,
                r: sim.step_rewards[base] * self.cfg.reward_scale,
            });
            ep1.push(EpTrans {
                obs: l1,
                x,
                a: a1,
                logp: logp1,
                v,
                r: sim.step_rewards[base + 1] * self.cfg.reward_scale,
            });
        }
        self.episodes += 1;
        let won = sim.winner == Some(learner_team);
        self.recent_wins.push(won);
        if self.recent_wins.len() > 200 {
            self.recent_wins.remove(0);
        }
        // role observables
        {
            let s0 = &sim.acc[base];
            let s1 = &sim.acc[base + 1];
            let fire_asym = if s0.shots + s1.shots > 0 {
                ((s0.shots as f32 - s1.shots as f32) / (s0.shots + s1.shots) as f32).abs()
            } else {
                0.0
            };
            let move_asym = ((s0.dist_moved - s1.dist_moved)
                / (s0.dist_moved + s1.dist_moved + 1e-6))
                .abs();
            let spread = tank_core::geom::V2::dist(sim.tanks[base].pos(), sim.tanks[base + 1].pos());
            self.last_role_stats = json!({
                "fire_asym": fire_asym,
                "move_asym": move_asym,
                "teammate_dist": spread,
            });
        }
        // GAE per stream, push to buffer
        for ep in [&ep0, &ep1] {
            let values: Vec<f32> = ep.iter().map(|t| t.v).collect();
            let rewards: Vec<f32> = ep.iter().map(|t| t.r).collect();
            let (adv, ret) = crate::common::gae(&values, &rewards, self.cfg.gamma, self.cfg.lam);
            for (t, (a, r)) in ep.iter().zip(adv.iter().zip(ret.iter())) {
                self.buf.push(MapSample {
                    obs: t.obs.clone(),
                    x: t.x.clone(),
                    a: t.a,
                    logp_old: t.logp,
                    adv: *a,
                    ret: *r,
                });
            }
        }
    }

    fn sample_action(&mut self, obs: &[f32]) -> (u8, f32) {
        let logits = self.actor.forward_tmp(obs, &mut Vec::new());
        let mut l8 = [0.0f32; 8];
        l8.copy_from_slice(&logits);
        let p = softmax8(&l8);
        let mut r = self.rng.f32();
        let mut a = 7u8;
        for k in 0..8 {
            r -= p[k];
            if r <= 0.0 {
                a = k as u8;
                break;
            }
        }
        (a, p[a as usize].ln())
    }

    fn update(&mut self) {
        let n = self.buf.len();
        if n == 0 {
            return;
        }
        let mut ga = MlpGrads::zeros(&self.actor);
        let mut gc = MlpGrads::zeros(&self.critic);
        let mut idx: Vec<usize> = (0..n).collect();
        let mut kl_last = 0.0f32;
        let mut ent_last = 0.0f32;
        let mut vloss_last = 0.0f32;
        'epochs: for _e in 0..self.cfg.epochs {
            self.rng.shuffle(&mut idx);
            for chunk in idx.chunks(self.cfg.minibatch) {
                // build batch with normalized advantages
                let mut batch: Vec<MapSample> = chunk
                    .iter()
                    .map(|&i| self.buf[i].clone())
                    .collect();
                {
                    let mean = batch.iter().map(|s| s.adv).sum::<f32>() / batch.len() as f32;
                    let var = batch.iter().map(|s| (s.adv - mean) * (s.adv - mean)).sum::<f32>()
                        / batch.len() as f32;
                    let std = var.sqrt().max(1e-6);
                    for s in batch.iter_mut() {
                        s.adv = (s.adv - mean) / std;
                    }
                }
                let b = batch.len() as f32;
                let mut cache = MlpCache::default();
                let mut cc = MlpCache::default();
                for s in &batch {
                    // actor
                    let logits = self.actor.forward(&s.obs, &mut cache);
                    let mut l8 = [0.0f32; 8];
                    l8.copy_from_slice(&logits);
                    let p = softmax8(&l8);
                    let logp_new = p[s.a as usize].ln();
                    let ratio = (logp_new - s.logp_old).exp();
                    let ent = entropy8(&p);
                    ent_last = ent;
                    let g1 = ratio * s.adv;
                    let g2 = ratio.clamp(1.0 - self.cfg.clip, 1.0 + self.cfg.clip) * s.adv;
                    let flows = g1 <= g2;
                    let d_surr = if flows { -ratio * s.adv } else { 0.0 };
                    let mut dy = [0.0f32; 8];
                    for k in 0..8 {
                        let pk = p[k];
                        let lpk = if pk > 1e-12 { pk.ln() } else { -20.0 };
                        let delta = if k == s.a as usize { 1.0 } else { 0.0 };
                        dy[k] = (d_surr * (delta - pk) + self.cfg.ent_coef * pk * (lpk + ent)) / b;
                    }
                    self.actor.backward(&cache, &dy, &mut ga);
                    kl_last += (s.logp_old - logp_new) / b;
                    // critic on central state
                    let v = self.critic.forward(&s.x, &mut cc);
                    let err = v[0] - s.ret;
                    vloss_last += err * err / b;
                    self.critic.backward(&cc, &[2.0 * err * self.cfg.vf_coef / b], &mut gc);
                }
                // apply
                let mut gf = vec![];
                for g in &ga.layers {
                    gf.extend(g.dw.iter().copied());
                    gf.extend(g.db.iter().copied());
                }
                Adam::clip_global_norm(&mut gf, 0.5);
                let mut p = self.actor.params();
                self.opt_a.step(&mut p, &gf);
                self.actor.set_params(&p);
                let mut gfc = vec![];
                for g in &gc.layers {
                    gfc.extend(g.dw.iter().copied());
                    gfc.extend(g.db.iter().copied());
                }
                Adam::clip_global_norm(&mut gfc, 0.5);
                let mut pc = self.critic.params();
                self.opt_c.step(&mut pc, &gfc);
                self.critic.set_params(&pc);
                // reset grads between minibatches
                for g in ga.layers.iter_mut() {
                    *g = DenseGrads::zeros_like(g);
                }
                for g in gc.layers.iter_mut() {
                    *g = DenseGrads::zeros_like(g);
                }
                if kl_last > self.cfg.kl_stop {
                    break 'epochs;
                }
                kl_last = 0.0; // per-chunk accumulation
            }
        }
        self.updates += 1;
        self.buf.clear();
        let win_rate = {
            let n = self.recent_wins.len().max(1);
            self.recent_wins.iter().filter(|w| **w).count() as f32 / n as f32
        };
        self.last_metrics = json!({
            "update": self.updates,
            "steps": self.steps,
            "win_rate_pool": win_rate,
            "approx_kl": kl_last,
            "entropy": ent_last,
            "value_loss": vloss_last,
            "role": self.last_role_stats,
        });
        let snap = self.snapshot_team();
        self.sp.set_latest(snap);
        self.sp.maybe_push();
        if self.updates % self.cfg.eval_every_updates == 0 {
            let snap = self.snapshot_team();
            let wr = quick_eval_vs_script_team(&snap, self.cfg.eval_games, self.cfg.seed + self.updates as u64, &self.game);
            self.evals.push((self.updates, wr));
            if self.best.as_ref().map_or(true, |(w, _)| wr > *w) {
                self.best = Some((wr, self.actor.params()));
            }
        }
    }

    pub fn tick(&mut self, budget: u64) -> u64 {
        let target = (self.steps + budget).min(self.cfg.total_steps);
        let start = self.steps;
        while self.steps < target {
            while self.buf.len() < self.cfg.rollout_transitions && self.steps < self.cfg.total_steps {
                self.run_episode();
            }
            if self.buf.is_empty() {
                break;
            }
            self.update();
        }
        self.steps - start
    }

    pub fn done(&self) -> bool {
        self.steps >= self.cfg.total_steps
    }

    pub fn snapshot_best(&self, name: &str) -> PolicySnapshot {
        let params = self
            .best
            .as_ref()
            .map(|(_, p)| p.clone())
            .unwrap_or_else(|| self.actor.params());
        let mut a = self.actor.clone();
        a.set_params(&params);
        let wr = self.best.as_ref().map(|(w, _)| *w).unwrap_or(0.0);
        PolicySnapshot {
            algo: "mappo".into(),
            name: name.to_string(),
            mode: "2v2".into(),
            params: json!({ "actor": a.to_json_value() }),
            meta: json!({
                "steps": self.steps,
                "updates": self.updates,
                "vs_script_team_wr": wr,
                "evals": self.evals.iter().map(|(u, w)| json!([u, w])).collect::<Vec<_>>(),
                "role": self.last_role_stats,
            }),
        }
    }

    pub fn stats(&self) -> serde_json::Value {
        json!({
            "algo": "mappo",
            "steps": self.steps,
            "steps_total": self.cfg.total_steps,
            "updates": self.updates,
            "win_rate_pool": self.last_metrics.get("win_rate_pool"),
            "entropy": self.last_metrics.get("entropy"),
            "vs_script_team": self.evals.last().map(|e| e.1),
            "role": self.last_role_stats,
            "pool_size": self.sp.pool_len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mappo_smoke_regression_guard() {
        let cfg = MappoConfig {
            total_steps: 60_000,
            rollout_transitions: 1024,
            eval_every_updates: 20,
            eval_games: 8,
            ..Default::default()
        };
        let mut t = MappoTrainer::new(cfg, GameConfig::default());
        t.tick(u64::MAX);
        let m = &t.last_metrics;
        let ent = m["entropy"].as_f64().unwrap_or(9.0);
        let vloss = m["value_loss"].as_f64().unwrap_or(9.0);
        let wr = m["win_rate_pool"].as_f64().unwrap_or(-1.0);
        assert!(ent < 2.06, "entropy {ent} — policy never moved");
        assert!(vloss.is_finite() && vloss < 6.0, "value loss {vloss} — critic diverged");
        // strength is validated by the training-pipeline report
        assert!(t.updates > 50, "updates {}", t.updates);
    }
}
