//! SDSAC — stabilized discrete soft actor-critic.
//!
//! Off-policy, experience replay + target networks. The stabilizing twists
//! versus vanilla discrete SAC:
//!   * Double-Average Q target (mean of the two Q nets) instead of the
//!     min-operator, which suppresses the pessimism spiral;
//!   * the entropy coefficient α is auto-tuned *and clipped* to
//!     [alpha_min, alpha_max], which prevents the α blow-up.
//! Actor gradient uses the exact discrete expectation
//! Σ_a π(a)·(α·logπ(a) − Q̄(a)) — no sampling needed.

use crate::common::{quick_eval_vs_script, SelfPlay};
use crate::policy::{MlpPolicy, PolicySnapshot};
use serde_json::json;
use std::collections::VecDeque;
use tank_core::config::{GameConfig, Mode, OBS_DIM};
use tank_core::policy::Policy;
use tank_core::rng::Rng;
use tank_core::MatchSim;
use tank_nn::adam::Adam;
use tank_nn::dense::Act;
use tank_nn::mlp::{Mlp, MlpCache, MlpGrads};

#[derive(Clone)]
pub struct SdsacConfig {
    pub total_steps: u64,
    pub warmup: u64,
    pub update_every: u64,
    pub batch: usize,
    pub gamma: f32,
    pub tau: f32,
    pub lr: f32,
    pub lr_alpha: f32,
    pub alpha_init: f32,
    pub alpha_min: f32,
    pub alpha_max: f32,
    pub target_ent: f32,
    pub reward_scale: f32,
    pub replay_cap: usize,
    pub push_every: u32,
    pub pool_cap: usize,
    pub eval_every_updates: u32,
    pub eval_games: u32,
    pub seed: u64,
}

impl Default for SdsacConfig {
    fn default() -> Self {
        SdsacConfig {
            total_steps: 400_000,
            warmup: 4_000,
            update_every: 2,
            batch: 128,
            gamma: 0.99,
            tau: 0.005,
            lr: 3e-4,
            lr_alpha: 3e-4,
            alpha_init: 0.10,
            alpha_min: 0.01,
            alpha_max: 0.60,
            target_ent: 0.9 * 8.0f32.ln(),
            reward_scale: 0.05,
            replay_cap: 80_000,
            push_every: 10,
            pool_cap: 12,
            eval_every_updates: 1500,
            eval_games: 12,
            seed: 200,
        }
    }
}

#[derive(Clone)]
struct Row {
    obs: Vec<f32>,
    a: u8,
    r: f32,
    done: bool,
    next_obs: Vec<f32>,
}

pub struct SdsacTrainer {
    pub cfg: SdsacConfig,
    pub game: GameConfig,
    pub rng: Rng,
    pub actor: Mlp,
    pub q1: Mlp,
    pub q2: Mlp,
    pub tq1: Mlp,
    pub tq2: Mlp,
    opt_actor: Adam,
    opt_q1: Adam,
    opt_q2: Adam,
    pub alpha: f32,
    pub sp: SelfPlay,
    replay: VecDeque<Row>,
    pub steps: u64,
    pub updates: u64,
    pub episodes: u64,
    pub recent_wins: Vec<bool>,
    pub last_ep_reward: f32,
    pub evals: Vec<(u64, f32)>,
    pub best: Option<(f32, Vec<f32>)>,
    pub last_metrics: serde_json::Value,
    cur_map: usize,
}

impl SdsacTrainer {
    pub fn new(cfg: SdsacConfig, game: GameConfig) -> SdsacTrainer {
        let mut rng = Rng::new(cfg.seed);
        let actor = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let q1 = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let q2 = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let tq1 = q1.clone();
        let tq2 = q2.clone();
        let opt_actor = Adam::new(actor.n_params(), cfg.lr);
        let opt_q1 = Adam::new(q1.n_params(), cfg.lr);
        let opt_q2 = Adam::new(q2.n_params(), cfg.lr);
        let sp = SelfPlay::new(cfg.seed ^ 0x5AC, cfg.push_every, cfg.pool_cap);
        let alpha_init = cfg.alpha_init;
        SdsacTrainer {
            cfg,
            game,
            rng,
            actor,
            q1,
            q2,
            tq1,
            tq2,
            opt_actor,
            opt_q1,
            opt_q2,
            alpha: alpha_init,
            sp,
            replay: VecDeque::new(),
            steps: 0,
            updates: 0,
            episodes: 0,
            recent_wins: Vec::new(),
            last_ep_reward: 0.0,
            evals: Vec::new(),
            best: None,
            last_metrics: json!({}),
            cur_map: 0,
        }
    }

    fn snapshot_actor(&self) -> PolicySnapshot {
        PolicySnapshot {
            algo: "sdsac".into(),
            name: "SDSAC".into(),
            mode: "1v1".into(),
            params: json!({ "actor": self.actor.to_json_value() }),
            meta: json!({ "steps": self.steps }),
        }
    }

    fn run_episode(&mut self) {
        let learner_team: u8 = (self.episodes % 2) as u8;
        let li = learner_team as usize;
        let oi = 1 - li;
        let mut sim = MatchSim::new(Mode::Duel1v1, self.cur_map, self.game);
        self.cur_map = (self.cur_map + 1) % 3;
        let seed = Rng::mix_seed(&[self.cfg.seed, self.episodes]);
        let mut opp = self.sp.spawn_opponent();
        opp.reset(seed ^ 0x0D11);
        let mut tmp = Vec::new();
        while !sim.done {
            let l_obs: Vec<f32> = sim.obs(li).to_vec();
            let o_obs = sim.obs(oi);
            let o_a = opp.act(&o_obs, true);
            // learner action
            let a: u8 = if self.steps < self.cfg.warmup {
                self.rng.below(8) as u8
            } else {
                let logits = self.actor.forward_tmp(&l_obs, &mut tmp);
                let mut l8 = [0.0f32; 8];
                l8.copy_from_slice(&logits);
                let p = crate::common::softmax8(&l8);
                let mut r = self.rng.f32();
                let mut a = 7u8;
                for k in 0..8 {
                    r -= p[k];
                    if r <= 0.0 {
                        a = k as u8;
                        break;
                    }
                }
                a
            };
            let actions: Vec<u8> = if li == 0 { vec![a, o_a] } else { vec![o_a, a] };
            sim.act(&actions);
            self.steps += 1;
            // push transition (s_t, a_t, r_t, done, s_{t+1});
            // for done rows the next_obs is not bootstrapped from
            let r = sim.step_rewards[li] * self.cfg.reward_scale;
            let done = sim.done;
            let next_obs: Vec<f32> = sim.obs(li).to_vec();
            self.push_row(Row {
                obs: l_obs,
                a,
                r,
                done,
                next_obs,
            });
        }
        self.episodes += 1;
        let won = sim.winner == Some(learner_team);
        self.recent_wins.push(won);
        if self.recent_wins.len() > 200 {
            self.recent_wins.remove(0);
        }
        self.last_ep_reward = sim.rewards[li];
    }

    fn push_row(&mut self, row: Row) {
        if self.replay.len() >= self.cfg.replay_cap {
            self.replay.pop_front();
        }
        self.replay.push_back(row);
    }

    fn soft_update(&mut self) {
        let tau = self.cfg.tau;
        for (t, o) in [( &mut self.tq1, &self.q1 ), ( &mut self.tq2, &self.q2 )] {
            let tp = t.params();
            let op = o.params();
            let mut np = tp.clone();
            for i in 0..np.len() {
                np[i] = tau * op[i] + (1.0 - tau) * tp[i];
            }
            t.set_params(&np);
        }
    }

    fn update(&mut self) {
        let b = self.cfg.batch;
        if self.replay.len() < b {
            return;
        }
        let n = self.replay.len();
        let mut cache = MlpCache::default();
        let mut ga = MlpGrads::zeros(&self.actor);
        let mut g1 = MlpGrads::zeros(&self.q1);
        let mut g2 = MlpGrads::zeros(&self.q2);
        let mut q_loss_sum = 0.0f32;
        let mut ent_sum = 0.0f32;
        let mut qbar_sum = 0.0f32;
        let batch_idx: Vec<usize> = (0..b).map(|_| self.rng.below(n as u32) as usize).collect();
        // targets (per row)
        let mut ys: Vec<f32> = Vec::with_capacity(b);
        {
            let mut next_p: Vec<[f32; 8]> = Vec::with_capacity(b);
            let mut qt1v: Vec<[f32; 8]> = Vec::with_capacity(b);
            let mut qt2v: Vec<[f32; 8]> = Vec::with_capacity(b);
            for &i in &batch_idx {
                let row = self.replay[i].clone();
                let logits = self.actor.forward_tmp(&row.next_obs, &mut Vec::new());
                let mut l8 = [0.0f32; 8];
                l8.copy_from_slice(&logits);
                next_p.push(crate::common::softmax8(&l8));
                let t1 = self.tq1.forward_tmp(&row.next_obs, &mut Vec::new());
                let t2 = self.tq2.forward_tmp(&row.next_obs, &mut Vec::new());
                let mut a1 = [0.0f32; 8];
                a1.copy_from_slice(&t1);
                let mut a2 = [0.0f32; 8];
                a2.copy_from_slice(&t2);
                qt1v.push(a1);
                qt2v.push(a2);
                // y
                let mut y = row.r;
                if !row.done {
                    let mut acc = 0.0f32;
                    for a in 0..8 {
                        let lp = if next_p.last().unwrap()[a] > 1e-12 {
                            next_p.last().unwrap()[a].ln()
                        } else {
                            -20.0
                        };
                        acc += next_p.last().unwrap()[a] * (0.5 * (qt1v.last().unwrap()[a] + qt2v.last().unwrap()[a]) - self.alpha * lp);
                    }
                    y += self.cfg.gamma * acc;
                }
                ys.push(y);
            }
            // critic + actor grads: each net forwards into `cache` and backs
            // up IMMEDIATELY (the cache holds that net's activations only)
            for (k, &i) in batch_idx.iter().enumerate() {
                let row = self.replay[i].clone();
                let y = ys[k];
                // --- q1: forward → backward
                let qout1 = self.q1.forward(&row.obs, &mut cache);
                let mut q1v = [0.0f32; 8];
                q1v.copy_from_slice(&qout1);
                let e1 = q1v[row.a as usize] - y;
                let mut d1 = [0.0f32; 8];
                d1[row.a as usize] = 2.0 * e1 / b as f32;
                self.q1.backward(&cache, &d1, &mut g1);
                // --- q2: forward → backward
                let qout2 = self.q2.forward(&row.obs, &mut cache);
                let mut q2v = [0.0f32; 8];
                q2v.copy_from_slice(&qout2);
                let e2 = q2v[row.a as usize] - y;
                let mut d2 = [0.0f32; 8];
                d2[row.a as usize] = 2.0 * e2 / b as f32;
                self.q2.backward(&cache, &d2, &mut g2);
                q_loss_sum += (e1 * e1 + e2 * e2) / b as f32;
                // --- actor (exact discrete expectation, double-average Q)
                let logits = self.actor.forward(&row.obs, &mut cache);
                let mut l8 = [0.0f32; 8];
                l8.copy_from_slice(&logits);
                let p = crate::common::softmax8(&l8);
                let h = crate::common::entropy8(&p);
                ent_sum += h;
                let mut v = [0.0f32; 8];
                for a in 0..8 {
                    let lp = if p[a] > 1e-12 { p[a].ln() } else { -20.0 };
                    let qbar = 0.5 * (q1v[a] + q2v[a]);
                    v[a] = self.alpha * (lp + 1.0) - qbar;
                    qbar_sum += qbar / b as f32;
                }
                let vbar: f32 = (0..8).map(|a| p[a] * v[a]).sum();
                let mut dy = [0.0f32; 8];
                for a in 0..8 {
                    dy[a] = p[a] * (v[a] - vbar) / b as f32;
                }
                self.actor.backward(&cache, &dy, &mut ga);
            }
        }
        // apply
        let apply = |net: &mut Mlp, opt: &mut Adam, grads: &MlpGrads| {
            let mut gf = vec![];
            for g in &grads.layers {
                gf.extend(g.dw.iter().copied());
                gf.extend(g.db.iter().copied());
            }
            Adam::clip_global_norm(&mut gf, 1.0);
            let mut p = net.params();
            opt.step(&mut p, &gf);
            net.set_params(&p);
        };
        apply(&mut self.q1, &mut self.opt_q1, &g1);
        apply(&mut self.q2, &mut self.opt_q2, &g2);
        apply(&mut self.actor, &mut self.opt_actor, &ga);
        // alpha update: dL/dα = (H − target_entropy); descent
        let h_mean = ent_sum / b as f32;
        self.alpha -= self.cfg.lr_alpha * (h_mean - self.cfg.target_ent);
        self.alpha = self.alpha.clamp(self.cfg.alpha_min, self.cfg.alpha_max);
        self.soft_update();
        self.updates += 1;
        let win_rate = {
            let n = self.recent_wins.len().max(1);
            self.recent_wins.iter().filter(|w| **w).count() as f32 / n as f32
        };
        self.last_metrics = json!({
            "update": self.updates,
            "steps": self.steps,
            "alpha": self.alpha,
            "entropy": h_mean,
            "q_loss": q_loss_sum,
            "qbar_mean": qbar_sum,
            "win_rate_pool": win_rate,
        });
        let snap = self.snapshot_actor();
        self.sp.set_latest(snap);
        self.sp.maybe_push();
        if self.updates % self.cfg.eval_every_updates as u64 == 0 {
            let snap = self.snapshot_actor();
            let wr = quick_eval_vs_script(&snap, self.cfg.eval_games, self.cfg.seed + self.updates, &self.game);
            self.evals.push((self.updates, wr));
            if self.best.as_ref().map_or(true, |(w, _)| wr > *w) {
                self.best = Some((wr, self.actor.params()));
            }
        }
    }

    pub fn tick(&mut self, budget: u64) -> u64 {
        let target = (self.steps + budget).min(self.cfg.total_steps);
        let start = self.steps;
        let mut last_update = self.steps.saturating_sub(1);
        while self.steps < target {
            self.run_episode();
            if self.steps > self.cfg.warmup {
                // catch up on all updates owed since the last one
                while last_update + self.cfg.update_every <= self.steps {
                    self.update();
                    last_update += self.cfg.update_every;
                }
            }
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
        PolicySnapshot {
            algo: "sdsac".into(),
            name: name.to_string(),
            mode: "1v1".into(),
            params: json!({ "actor": a.to_json_value() }),
            meta: json!({
                "steps": self.steps,
                "updates": self.updates,
                "alpha_final": self.alpha,
                "vs_script_wr": self.best.as_ref().map(|(w, _)| *w).unwrap_or(0.0),
                "evals": self.evals.iter().map(|(u, w)| json!([u, w])).collect::<Vec<_>>(),
            }),
        }
    }

    pub fn stats(&self) -> serde_json::Value {
        json!({
            "algo": "sdsac",
            "steps": self.steps,
            "steps_total": self.cfg.total_steps,
            "updates": self.updates,
            "alpha": self.alpha,
            "entropy": self.last_metrics.get("entropy"),
            "q_loss": self.last_metrics.get("q_loss"),
            "win_rate_pool": self.last_metrics.get("win_rate_pool"),
            "vs_script": self.evals.last().map(|e| e.1),
            "pool_size": self.sp.pool_len(),
        })
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actor_gradient_matches_numerical() {
        // J = Σ_a p(a)·(α·log p_a − q̄_a), gradient wrt logits via backward path
        use crate::common::softmax8;
        let mut rng = Rng::new(5);
        let mut actor = Mlp::new(&[OBS_DIM, 32, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let q1 = Mlp::new(&[OBS_DIM, 32, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let q2 = Mlp::new(&[OBS_DIM, 32, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let obs: Vec<f32> = (0..OBS_DIM).map(|i| ((i * 37) % 19) as f32 / 19.0 - 0.5).collect();
        let alpha = 0.12f32;
        let loss = |a: &Mlp| -> f32 {
            let l = a.forward_tmp(&obs, &mut Vec::new());
            let mut l8 = [0.0f32; 8];
            l8.copy_from_slice(&l);
            let p = softmax8(&l8);
            let q1v = q1.forward_tmp(&obs, &mut Vec::new());
            let q2v = q2.forward_tmp(&obs, &mut Vec::new());
            let mut s = 0.0f32;
            for k in 0..8 {
                let lp = if p[k] > 1e-12 { p[k].ln() } else { -20.0 };
                let qbar = 0.5 * (q1v[k] + q2v[k]);
                s += p[k] * (alpha * lp - qbar);
            }
            s
        };
        // analytic
        let mut cache = MlpCache::default();
        let logits = actor.forward(&obs, &mut cache);
        let mut l8 = [0.0f32; 8];
        l8.copy_from_slice(&logits);
        let p = softmax8(&l8);
        let q1v = q1.forward_tmp(&obs, &mut Vec::new());
        let q2v = q2.forward_tmp(&obs, &mut Vec::new());
        let mut v = [0.0f32; 8];
        for a in 0..8 {
            let lp = if p[a] > 1e-12 { p[a].ln() } else { -20.0 };
            v[a] = alpha * (lp + 1.0) - 0.5 * (q1v[a] + q2v[a]);
        }
        let vbar: f32 = (0..8).map(|a| p[a] * v[a]).sum();
        let mut dy = [0.0f32; 8];
        for a in 0..8 {
            dy[a] = p[a] * (v[a] - vbar);
        }
        let mut ga = MlpGrads::zeros(&actor);
        actor.backward(&cache, &dy, &mut ga);
        let mut ana = vec![];
        for g in &ga.layers {
            ana.extend(g.dw.iter().copied());
            ana.extend(g.db.iter().copied());
        }
        // numerical
        let flat = actor.params();
        let eps = 2e-3;
        let mut num = vec![0.0f32; flat.len()];
        for i in 0..flat.len() {
            let mut a2 = actor.clone();
            let mut p2 = flat.clone();
            p2[i] += eps;
            a2.set_params(&p2);
            let fp = loss(&a2);
            p2[i] -= 2.0 * eps;
            a2.set_params(&p2);
            let fm = loss(&a2);
            num[i] = (fp - fm) / (2.0 * eps);
        }
        let mut worst = 0.0f32;
        for i in 0..flat.len() {
            let err = (ana[i] - num[i]).abs();
            let scale = 1e-3 + ana[i].abs().max(num[i].abs()) * 0.1;
            worst = worst.max(err / scale);
            assert!(err / scale < 0.25, "param {i}: ana={} num={}", ana[i], num[i]);
        }
        assert!(worst < 0.25);
    }

    #[test]
    fn sdsac_smoke_regression_guard() {
        let cfg = SdsacConfig {
            total_steps: 60_000,
            warmup: 2_000,
            update_every: 8,
            eval_every_updates: 300,
            eval_games: 8,
            ..Default::default()
        };
        let mut t = SdsacTrainer::new(cfg, GameConfig::default());
        t.tick(u64::MAX);
        let m = &t.last_metrics;
        let qloss = m["q_loss"].as_f64().unwrap_or(9.0);
        let wr = m["win_rate_pool"].as_f64().unwrap_or(-1.0);
        let alpha = t.alpha;
        assert!((0.01..=0.6).contains(&alpha), "alpha {alpha} left its clip range");
        assert!(qloss < 2.0, "q loss {qloss} — critics diverged");
        // strength is validated by the training-pipeline report
        assert!(t.updates > 500, "updates {}", t.updates);
    }
}
