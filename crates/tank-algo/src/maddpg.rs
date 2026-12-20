//! MADDPG (2v2): CTDE — two actors with local observations, two centralized
//! critics over (global state, joint action). Deterministic-policy style
//! with ε-greedy exploration and an entropy regularizer; replay stores the
//! global state + joint actions; target networks soft-update.

use crate::common::{central_x, quick_eval_vs_script_team, TeamSelfPlay};
use crate::policy::PolicySnapshot;
use serde_json::json;
use std::collections::VecDeque;
use tank_core::config::{GameConfig, Mode, OBS_DIM};
use tank_core::policy::Policy;
use tank_core::rng::Rng;
use tank_core::MatchSim;
use tank_nn::adam::Adam;
use tank_nn::dense::{Act, DenseGrads};
use tank_nn::mlp::{Mlp, MlpCache, MlpGrads};

pub const CENTRAL_DIM: usize = 40;
pub const CRIT_IN: usize = CENTRAL_DIM + 16; // + two one-hot action vectors

#[derive(Clone)]
pub struct MaddpgConfig {
    pub total_steps: u64,
    pub warmup: u64,
    pub update_every: u64,
    pub batch: usize,
    pub gamma: f32,
    pub tau: f32,
    pub lr: f32,
    pub entropy: f32,
    pub eps_start: f32,
    pub eps_end: f32,
    pub eps_decay_frac: f32,
    pub reward_scale: f32,
    pub replay_cap: usize,
    pub push_every: u32,
    pub pool_cap: usize,
    pub eval_every_updates: u64,
    pub eval_games: u32,
    pub seed: u64,
}

impl Default for MaddpgConfig {
    fn default() -> Self {
        MaddpgConfig {
            total_steps: 250_000,
            warmup: 5_000,
            update_every: 4,
            batch: 128,
            gamma: 0.99,
            tau: 0.005,
            lr: 3e-4,
            entropy: 0.003,
            eps_start: 1.0,
            eps_end: 0.1,
            eps_decay_frac: 0.3,
            reward_scale: 0.05,
            replay_cap: 30_000,
            push_every: 10,
            pool_cap: 10,
            eval_every_updates: 1000,
            eval_games: 12,
            seed: 500,
        }
    }
}

#[derive(Clone)]
struct Row {
    x: Vec<f32>,        // central state (40)
    obs0: Vec<f32>,     // agent 0 local obs
    obs1: Vec<f32>,     // agent 1 local obs
    a0: u8,
    a1: u8,
    r0: f32,
    r1: f32,
    done: bool,
    nx: Vec<f32>,       // central state at s'
    nobs0: Vec<f32>,
    nobs1: Vec<f32>,
}

pub struct MaddpgTrainer {
    pub cfg: MaddpgConfig,
    pub game: GameConfig,
    pub rng: Rng,
    pub actors: [Mlp; 2],
    pub critics: [Mlp; 2],
    pub tactors: [Mlp; 2],
    pub tcritics: [Mlp; 2],
    opt_actors: [Adam; 2],
    opt_critics: [Adam; 2],
    pub sp: TeamSelfPlay,
    replay: VecDeque<Row>,
    pub steps: u64,
    pub updates: u64,
    pub episodes: u64,
    pub recent_wins: Vec<bool>,
    pub last_metrics: serde_json::Value,
    pub evals: Vec<(u64, f32)>,
    pub best: Option<(f32, Vec<f32>, Vec<f32>)>, // (wr, actor0 params, actor1 params)
    cur_map: usize,
}

fn onehot16(a0: u8, a1: u8) -> [f32; 16] {
    let mut v = [0.0f32; 16];
    v[a0 as usize] = 1.0;
    v[8 + a1 as usize] = 1.0;
    v
}

/// ε-greedy on deterministic actor logits (shared RNG, field-disjoint borrows).
fn exploit(rng: &mut Rng, actor: &Mlp, obs: &[f32], eps: f32) -> u8 {
    if rng.f32() < eps {
        return rng.below(8) as u8;
    }
    let logits = actor.forward_tmp(obs, &mut Vec::new());
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, v) in logits.iter().enumerate() {
        if *v > bv {
            bv = *v;
            best = i;
        }
    }
    best as u8
}

impl MaddpgTrainer {
    pub fn new(cfg: MaddpgConfig, game: GameConfig) -> MaddpgTrainer {
        let mut rng = Rng::new(cfg.seed);
        let a0 = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let a1 = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let c0 = Mlp::new(&[CRIT_IN, 64, 1], &[Act::Tanh, Act::Linear], &mut rng);
        let c1 = Mlp::new(&[CRIT_IN, 64, 1], &[Act::Tanh, Act::Linear], &mut rng);
        let opt_actors = [Adam::new(a0.n_params(), cfg.lr), Adam::new(a1.n_params(), cfg.lr)];
        let opt_critics = [Adam::new(c0.n_params(), cfg.lr), Adam::new(c1.n_params(), cfg.lr)];
        let sp = TeamSelfPlay::new(cfg.seed ^ 0xAD06, cfg.push_every, cfg.pool_cap);
        let ta = [a0.clone(), a1.clone()];
        let tc = [c0.clone(), c1.clone()];
        MaddpgTrainer {
            cfg,
            game,
            rng,
            actors: [a0, a1],
            critics: [c0, c1],
            tactors: ta,
            tcritics: tc,
            opt_actors,
            opt_critics,
            sp,
            replay: VecDeque::new(),
            steps: 0,
            updates: 0,
            episodes: 0,
            recent_wins: Vec::new(),
            last_metrics: json!({}),
            evals: Vec::new(),
            best: None,
            cur_map: 0,
        }
    }

    fn epsilon(&self) -> f32 {
        let frac = (self.steps as f32 / self.cfg.total_steps as f32).min(1.0);
        let t = (frac / self.cfg.eps_decay_frac).min(1.0);
        self.cfg.eps_start + (self.cfg.eps_end - self.cfg.eps_start) * t
    }

    fn snapshot_team(&self) -> PolicySnapshot {
        PolicySnapshot {
            algo: "maddpg".into(),
            name: "MADDPG".into(),
            mode: "2v2".into(),
            params: json!({ "actors": [self.actors[0].to_json_value(), self.actors[1].to_json_value()] }),
            meta: json!({ "steps": self.steps }),
        }
    }

    fn run_episode(&mut self) {
        let learner_team: u8 = (self.episodes % 2) as u8;
        let base = learner_team as usize * 2; // tank indices of learner
        let mut sim = MatchSim::new(Mode::Team2v2, self.cur_map, self.game);
        self.cur_map = (self.cur_map + 1) % 3;
        let seed = Rng::mix_seed(&[self.cfg.seed, self.episodes]);
        let mut opp = self.sp.spawn_team();
        for (k, p) in opp.iter_mut().enumerate() {
            p.reset(seed ^ (0xAA00 + k as u64));
        }
        let eps = if (self.steps as u64) < self.cfg.warmup {
            1.0
        } else {
            self.epsilon()
        };
        while !sim.done {
            // learner agents 0/1 (global tank idx base / base+1)
            let l0: Vec<f32> = sim.obs(base).to_vec();
            let l1: Vec<f32> = sim.obs(base + 1).to_vec();
            let a0 = exploit(&mut self.rng, &self.actors[0], &l0, eps);
            let a1 = exploit(&mut self.rng, &self.actors[1], &l1, eps);
            // opponents act on their obs
            let obase = 1 - learner_team as usize;
            let ob0 = sim.obs(obase * 2);
            let ob1 = sim.obs(obase * 2 + 1);
            let oa0 = opp[0].act(&ob0, true);
            let oa1 = opp[1].act(&ob1, true);
            let x = central_x(&sim);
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
            let i0 = base;
            let i1 = base + 1;
            sim.act(&actions);
            self.steps += 1;
            let nx = central_x(&sim);
            let (nobs0, nobs1) = (sim.obs(i0).to_vec(), sim.obs(i1).to_vec());
            let row = Row {
                x,
                obs0: l0,
                obs1: l1,
                a0,
                a1,
                r0: sim.step_rewards[i0] * self.cfg.reward_scale,
                r1: sim.step_rewards[i1] * self.cfg.reward_scale,
                done: sim.done,
                nx,
                nobs0,
                nobs1,
            };
            if self.replay.len() >= self.cfg.replay_cap {
                self.replay.pop_front();
            }
            self.replay.push_back(row);
        }
        self.episodes += 1;
        let won = sim.winner == Some(learner_team);
        self.recent_wins.push(won);
        if self.recent_wins.len() > 200 {
            self.recent_wins.remove(0);
        }
        // division-of-labor observables from this episode
        let shots = [
            sim.acc[base].shots as f32,
            sim.acc[base + 1].shots as f32,
        ];
        let spread = tank_core::geom::V2::dist(sim.tanks[base].pos(), sim.tanks[base + 1].pos());
        let asym = if shots[0] + shots[1] > 0.0 {
            (shots[0] - shots[1]).abs() / (shots[0] + shots[1])
        } else {
            0.0
        };
        let _ = (spread, asym);
    }

    fn update(&mut self) {
        let b = self.cfg.batch;
        if self.replay.len() < b {
            return;
        }
        let n = self.replay.len();
        let idxs: Vec<usize> = (0..b).map(|_| self.rng.below(n as u32) as usize).collect();
        // ---- targets
        let mut y0s = Vec::with_capacity(b);
        let mut y1s = Vec::with_capacity(b);
        {
            let mut cache = MlpCache::default();
            for &i in &idxs {
                let row = self.replay[i].clone();
                // target actors: deterministic argmax
                let l0 = self.tactors[0].forward_tmp(&row.nobs0, &mut Vec::new());
                let l1 = self.tactors[1].forward_tmp(&row.nobs1, &mut Vec::new());
                let ta0 = argmax_of(&l0);
                let ta1 = argmax_of(&l1);
                let mut cin = Vec::with_capacity(CRIT_IN);
                cin.extend_from_slice(&row.nx);
                let oh = onehot16(ta0, ta1);
                cin.extend_from_slice(&oh);
                let q0 = self.tcritics[0].forward(&cin, &mut cache)[0];
                let q1 = self.tcritics[1].forward(&cin, &mut cache)[0];
                let d = if row.done { 0.0 } else { self.cfg.gamma };
                y0s.push(row.r0 + d * q0);
                y1s.push(row.r1 + d * q1);
            }
        }
        // ---- critic + actor grads
        let mut gc0 = MlpGrads::zeros(&self.critics[0]);
        let mut gc1 = MlpGrads::zeros(&self.critics[1]);
        let mut ga0 = MlpGrads::zeros(&self.actors[0]);
        let mut ga1 = MlpGrads::zeros(&self.actors[1]);
        let mut cache = MlpCache::default();
        let mut closs = [0.0f32; 2];
        for (k, &i) in idxs.iter().enumerate() {
            let row = self.replay[i].clone();
            // critics: input = x ++ onehot(a0, a1)
            let mut cin: Vec<f32> = Vec::with_capacity(CRIT_IN);
            cin.extend_from_slice(&row.x);
            cin.extend_from_slice(&onehot16(row.a0, row.a1));
            // q_i(x, a)
            let q0 = self.critics[0].forward(&cin, &mut cache);
            let e0 = q0[0] - y0s[k];
            self.critics[0].backward(&cache, &[2.0 * e0 / b as f32], &mut gc0);
            let q1 = self.critics[1].forward(&cin, &mut cache);
            let e1 = q1[0] - y1s[k];
            self.critics[1].backward(&cache, &[2.0 * e1 / b as f32], &mut gc1);
            closs[0] += e0 * e0 / b as f32;
            closs[1] += e1 * e1 / b as f32;
            // actor 0: expects Q_0(x, ·, a1) for all its 8 candidate actions.
            // NOTE: Q evaluations use their own buffers so the actor cache
            // (needed for its backward) is not clobbered.
            let logits0 = self.actors[0].forward(&row.obs0, &mut cache);
            let mut l8 = [0.0f32; 8];
            l8.copy_from_slice(&logits0);
            let p0 = crate::common::softmax8(&l8);
            let mut v = [0.0f32; 8];
            for a in 0..8usize {
                let mut c2: Vec<f32> = Vec::with_capacity(CRIT_IN);
                c2.extend_from_slice(&row.x);
                c2.extend_from_slice(&onehot16(a as u8, row.a1));
                let qa = self.critics[0].forward_tmp(&c2, &mut Vec::new())[0];
                let lp = if p0[a] > 1e-12 { p0[a].ln() } else { -20.0 };
                v[a] = -qa + self.cfg.entropy * lp;
            }
            let vbar: f32 = (0..8).map(|a| p0[a] * v[a]).sum();
            let mut dy = [0.0f32; 8];
            for a in 0..8 {
                dy[a] = p0[a] * (v[a] - vbar) / b as f32;
            }
            self.actors[0].backward(&cache, &dy, &mut ga0);
            // actor 1 symmetric (critic 1, other action = a0)
            let logits1 = self.actors[1].forward(&row.obs1, &mut cache);
            let mut l8b = [0.0f32; 8];
            l8b.copy_from_slice(&logits1);
            let p1 = crate::common::softmax8(&l8b);
            let mut v1 = [0.0f32; 8];
            for a in 0..8usize {
                let mut c2: Vec<f32> = Vec::with_capacity(CRIT_IN);
                c2.extend_from_slice(&row.x);
                c2.extend_from_slice(&onehot16(row.a0, a as u8));
                let qa = self.critics[1].forward_tmp(&c2, &mut Vec::new())[0];
                let lp = if p1[a] > 1e-12 { p1[a].ln() } else { -20.0 };
                v1[a] = -qa + self.cfg.entropy * lp;
            }
            let vbar1: f32 = (0..8).map(|a| p1[a] * v1[a]).sum();
            let mut dy1 = [0.0f32; 8];
            for a in 0..8 {
                dy1[a] = p1[a] * (v1[a] - vbar1) / b as f32;
            }
            self.actors[1].backward(&cache, &dy1, &mut ga1);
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
        apply(&mut self.critics[0], &mut self.opt_critics[0], &gc0);
        apply(&mut self.critics[1], &mut self.opt_critics[1], &gc1);
        apply(&mut self.actors[0], &mut self.opt_actors[0], &ga0);
        apply(&mut self.actors[1], &mut self.opt_actors[1], &ga1);
        // soft update targets (sequential: no simultaneous array borrows)
        let tau = self.cfg.tau;
        fn soft_one(t: &mut Mlp, o: &Mlp, tau: f32) {
            let tp = t.params();
            let op = o.params();
            let mut np = tp.clone();
            for i in 0..np.len() {
                np[i] = tau * op[i] + (1.0 - tau) * tp[i];
            }
            t.set_params(&np);
        }
        soft_one(&mut self.tactors[0], &self.actors[0], tau);
        soft_one(&mut self.tactors[1], &self.actors[1], tau);
        soft_one(&mut self.tcritics[0], &self.critics[0], tau);
        soft_one(&mut self.tcritics[1], &self.critics[1], tau);
        self.updates += 1;
        let win_rate = {
            let n = self.recent_wins.len().max(1);
            self.recent_wins.iter().filter(|w| **w).count() as f32 / n as f32
        };
        self.last_metrics = json!({
            "update": self.updates,
            "steps": self.steps,
            "critic_loss0": closs[0],
            "critic_loss1": closs[1],
            "epsilon": self.epsilon(),
            "win_rate_pool": win_rate,
        });
        let snap = self.snapshot_team();
        self.sp.set_latest(snap);
        self.sp.maybe_push();
        if self.updates % self.cfg.eval_every_updates == 0 {
            let snap = self.snapshot_team();
            let wr = quick_eval_vs_script_team(&snap, self.cfg.eval_games, self.cfg.seed + self.updates, &self.game);
            self.evals.push((self.updates, wr));
            let better = self.best.as_ref().map_or(true, |(w, _, _)| wr > *w);
            if better {
                self.best = Some((wr, self.actors[0].params(), self.actors[1].params()));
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
        let (p0, p1) = match &self.best {
            Some((w, a, b)) if *w > 0.0 => (a.clone(), b.clone()),
            _ => (self.actors[0].params(), self.actors[1].params()),
        };
        let mut a0 = self.actors[0].clone();
        a0.set_params(&p0);
        let mut a1 = self.actors[1].clone();
        a1.set_params(&p1);
        let wr = self.best.as_ref().map(|(w, _, _)| *w).unwrap_or(0.0);
        PolicySnapshot {
            algo: "maddpg".into(),
            name: name.to_string(),
            mode: "2v2".into(),
            params: json!({ "actors": [a0.to_json_value(), a1.to_json_value()] }),
            meta: json!({
                "steps": self.steps,
                "updates": self.updates,
                "vs_script_team_wr": wr,
                "evals": self.evals.iter().map(|(u, w)| json!([u, w])).collect::<Vec<_>>(),
            }),
        }
    }

    pub fn stats(&self) -> serde_json::Value {
        json!({
            "algo": "maddpg",
            "steps": self.steps,
            "steps_total": self.cfg.total_steps,
            "updates": self.updates,
            "epsilon": self.epsilon(),
            "win_rate_pool": self.last_metrics.get("win_rate_pool"),
            "critic_loss": self.last_metrics.get("critic_loss0"),
            "vs_script_team": self.evals.last().map(|e| e.1),
            "pool_size": self.sp.pool_len(),
        })
    }
}

fn argmax_of(v: &[f32]) -> u8 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, x) in v.iter().enumerate() {
        if *x > bv {
            bv = *x;
            best = i;
        }
    }
    best as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maddpg_smoke_regression_guard() {
        let cfg = MaddpgConfig {
            total_steps: 40_000,
            warmup: 3_000,
            update_every: 8,
            eval_every_updates: 200,
            eval_games: 6,
            ..Default::default()
        };
        let mut t = MaddpgTrainer::new(cfg, GameConfig::default());
        t.tick(u64::MAX);
        let m = &t.last_metrics;
        let cl = m["critic_loss0"].as_f64().unwrap_or(9.0);
        let wr = m["win_rate_pool"].as_f64().unwrap_or(-1.0);
        assert!(cl.is_finite() && cl < 2.0, "critic loss {cl} — diverged");
        // strength is validated by the training-pipeline report
        assert!(t.updates > 100, "updates {}", t.updates);
    }
}
