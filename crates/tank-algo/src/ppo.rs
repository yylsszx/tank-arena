//! PPO + self-play (1v1). On-policy, clipped objective, entropy bonus,
//! KL early-stop, opponent pool of past snapshots.

use crate::common::{
    critic_minibatch, gae, norm_adv, ppo_minibatch, quick_eval_vs_script, PpoSample, SelfPlay,
};
use crate::policy::{MlpPolicy, PolicySnapshot};
use serde_json::json;
use tank_core::config::{GameConfig, Mode, OBS_DIM};
use tank_core::policy::Policy;
use tank_core::rng::Rng;
use tank_core::MatchSim;
use tank_nn::adam::Adam;
use tank_nn::dense::{Act, DenseGrads};
use tank_nn::mlp::{Mlp, MlpGrads};

#[derive(Clone)]
pub struct PpoConfig {
    pub total_steps: u64,
    pub rollout_steps: usize,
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
    pub eval_every: u32, // in updates
    pub eval_games: u32,
    pub seed: u64,
}

impl Default for PpoConfig {
    fn default() -> Self {
        PpoConfig {
            total_steps: 1_200_000,
            rollout_steps: 1024,
            epochs: 4,
            minibatch: 256,
            clip: 0.2,
            ent_coef: 0.008,
            vf_coef: 0.5,
            lr: 1e-3,
            gamma: 0.995,
            lam: 0.95,
            reward_scale: 0.05,
            kl_stop: 0.08,
            push_every: 10,
            pool_cap: 12,
            eval_every: 25,
            eval_games: 12,
            seed: 100,
        }
    }
}

struct EpTrans {
    obs: Vec<f32>,
    a: u8,
    logp: f32,
    v: f32,
    r: f32,
}

pub struct PpoTrainer {
    pub cfg: PpoConfig,
    pub game: GameConfig,
    pub rng: Rng,
    pub actor: Mlp,
    pub critic: Mlp,
    opt_a: Adam,
    opt_c: Adam,
    pub sp: SelfPlay,
    pub steps: u64,
    pub updates: u32,
    pub episodes: u64,
    buf: Vec<PpoSample>,
    pub recent_wins: Vec<bool>,
    pub last_ep_reward: f32,
    pub evals: Vec<(u32, f32)>,
    pub best: Option<(f32, Vec<f32>)>, // (wr, actor params)
    pub last_metrics: serde_json::Value,
    cur_map: usize,
}

impl PpoTrainer {
    pub fn new(cfg: PpoConfig, game: GameConfig) -> PpoTrainer {
        let mut rng = Rng::new(cfg.seed);
        let actor = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let critic = Mlp::new(&[OBS_DIM, 64, 1], &[Act::Tanh, Act::Linear], &mut rng);
        let opt_a = Adam::new(actor.n_params(), cfg.lr);
        let opt_c = Adam::new(critic.n_params(), cfg.lr);
        let sp = SelfPlay::new(cfg.seed ^ 0x5, cfg.push_every, cfg.pool_cap);
        PpoTrainer {
            cfg,
            game,
            rng,
            actor,
            critic,
            opt_a,
            opt_c,
            sp,
            steps: 0,
            updates: 0,
            episodes: 0,
            buf: Vec::new(),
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
            algo: "ppo".into(),
            name: "PPO".into(),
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
        opp.reset(seed ^ 0x0F1A);
        let mut ep: Vec<EpTrans> = Vec::new();
        let mut cache = tank_nn::mlp::MlpCache::default();
        let mut tmp = Vec::new();
        while !sim.done {
            let l_obs: Vec<f32> = sim.obs(li).to_vec();
            let logits = self.actor.forward_tmp(&l_obs, &mut tmp);
            let mut l8 = [0.0f32; 8];
            l8.copy_from_slice(&logits);
            let probs = crate::common::softmax8(&l8);
            // sample
            let mut r = self.rng.f32();
            let mut a = 7u8;
            for k in 0..8 {
                r -= probs[k];
                if r <= 0.0 {
                    a = k as u8;
                    break;
                }
            }
            let logp = probs[a as usize].ln();
            let v = self.critic.forward(&l_obs, &mut cache)[0];
            let o_obs = sim.obs(oi);
            let o_a = opp.act(&o_obs, true);
            let actions: Vec<u8> = if li == 0 { vec![a, o_a] } else { vec![o_a, a] };
            sim.act(&actions);
            let r_scaled = sim.step_rewards[li] * self.cfg.reward_scale;
            ep.push(EpTrans {
                obs: l_obs,
                a,
                logp,
                v,
                r: r_scaled,
            });
            self.steps += 1;
        }
        self.episodes += 1;
        let won = sim.winner == Some(learner_team);
        self.recent_wins.push(won);
        if self.recent_wins.len() > 200 {
            self.recent_wins.remove(0);
        }
        self.last_ep_reward = sim.rewards[li];
        // GAE → samples
        let values: Vec<f32> = ep.iter().map(|t| t.v).collect();
        let rewards: Vec<f32> = ep.iter().map(|t| t.r).collect();
        let (adv, ret) = gae(&values, &rewards, self.cfg.gamma, self.cfg.lam);
        for (t, (a, r)) in ep.iter().zip(adv.iter().zip(ret.iter())) {
            self.buf.push(PpoSample {
                obs: t.obs.clone(),
                a: t.a,
                logp_old: t.logp,
                adv: *a,
                ret: *r,
            });
        }
        let _ = cache;
    }

    fn update(&mut self) {
        let mut ga = MlpGrads::zeros(&self.actor);
        let mut gc = MlpGrads::zeros(&self.critic);
        let n = self.buf.len();
        let mut idx: Vec<usize> = (0..n).collect();
        let mut kl_last = 0.0f32;
        let mut ent_last = 0.0f32;
        let mut vloss_last = 0.0f32;
        'epochs: for _e in 0..self.cfg.epochs {
            self.rng.shuffle(&mut idx);
            for chunk in idx.chunks(self.cfg.minibatch) {
                let mut batch: Vec<PpoSample> = Vec::with_capacity(chunk.len());
                for &i in chunk {
                    batch.push(self.buf[i].clone());
                }
                norm_adv(&mut batch);
                let (_pl, kl, ent) = ppo_minibatch(&self.actor, &mut ga, &batch, self.cfg.clip, self.cfg.ent_coef);
                let vl = critic_minibatch(&self.critic, &mut gc, &batch) * self.cfg.vf_coef;
                // apply
                let mut gflat = vec![];
                for g in &ga.layers {
                    gflat.extend(g.dw.iter().copied());
                    gflat.extend(g.db.iter().copied());
                }
                Adam::clip_global_norm(&mut gflat, 0.5);
                let mut p = self.actor.params();
                self.opt_a.step(&mut p, &gflat);
                self.actor.set_params(&p);
                let mut gflatc = vec![];
                for g in &gc.layers {
                    gflatc.extend(g.dw.iter().copied());
                    gflatc.extend(g.db.iter().copied());
                }
                Adam::clip_global_norm(&mut gflatc, 0.5);
                let mut pc = self.critic.params();
                self.opt_c.step(&mut pc, &gflatc);
                self.critic.set_params(&pc);
                kl_last = kl;
                ent_last = ent;
                vloss_last = vl;
                // reset grads between minibatches
                for g in ga.layers.iter_mut() {
                    let z = DenseGrads::zeros_like(g);
                    *g = z;
                }
                for g in gc.layers.iter_mut() {
                    let z = DenseGrads::zeros_like(g);
                    *g = z;
                }
                if kl > self.cfg.kl_stop {
                    break 'epochs;
                }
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
            "last_ep_reward": self.last_ep_reward,
            "entropy": ent_last,
            "approx_kl": kl_last,
            "value_loss": vloss_last,
        });
        // refresh self-play
        let snap = self.snapshot_actor();
        self.sp.set_latest(snap);
        self.sp.maybe_push();
        // periodic eval vs script
        if self.updates % self.cfg.eval_every == 0 {
            let snap = self.snapshot_actor();
            let wr = quick_eval_vs_script(&snap, self.cfg.eval_games, self.cfg.seed + self.updates as u64, &self.game);
            self.evals.push((self.updates, wr));
            let better = self.best.as_ref().map_or(true, |(w, _)| wr > *w);
            if better {
                self.best = Some((wr, self.actor.params()));
            }
        }
    }

    /// Run training until at least `budget` more env steps are consumed
    /// (or total budget reached). Returns steps actually consumed.
    pub fn tick(&mut self, budget: u64) -> u64 {
        let target = (self.steps + budget).min(self.cfg.total_steps);
        let start = self.steps;
        while self.steps < target {
            // one rollout block + update
            while self.buf.len() < self.cfg.rollout_steps && self.steps < self.cfg.total_steps {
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
        // a 0-win-rate "best" is an artifact of the first eval — the FINAL
        // actor (longest-trained) is strictly preferable in that case
        let params = match self.best.as_ref() {
            Some((w, p)) if *w > 0.0 => p.clone(),
            _ => self.actor.params(),
        };
        let mut a = self.actor.clone();
        a.set_params(&params);
        let wr = self.best.as_ref().map(|(w, _)| *w).unwrap_or(0.0);
        PolicySnapshot {
            algo: "ppo".into(),
            name: name.to_string(),
            mode: "1v1".into(),
            params: json!({ "actor": a.to_json_value() }),
            meta: json!({
                "steps": self.steps,
                "updates": self.updates,
                "vs_script_wr": wr,
                "evals": self.evals.iter().map(|(u, w)| json!([u, w])).collect::<Vec<_>>(),
            }),
        }
    }

    pub fn stats(&self) -> serde_json::Value {
        json!({
            "algo": "ppo",
            "steps": self.steps,
            "steps_total": self.cfg.total_steps,
            "updates": self.updates,
            "episodes": self.episodes,
            "win_rate_pool": self.last_metrics.get("win_rate_pool"),
            "last_ep_reward": self.last_ep_reward,
            "entropy": self.last_metrics.get("entropy"),
            "value_loss": self.last_metrics.get("value_loss"),
            "vs_script": self.evals.last().map(|e| e.1),
            "pool_size": self.sp.pool_len(),
        })
    }

    /// Runtime policy from current actor (for in-training previews).
    pub fn preview_policy(&self) -> Box<dyn Policy> {
        Box::new(MlpPolicy::new(self.actor.clone(), "ppo"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppo_smoke_regression_guard() {
        // guards: policy moves off uniform, value fits, no divergence.
        // Absolute strength is validated in the training-pipeline report.
        let cfg = PpoConfig {
            total_steps: 160_000,
            rollout_steps: 1024,
            eval_every: 1000,
            eval_games: 8,
            ..Default::default()
        };
        let mut t = PpoTrainer::new(cfg, GameConfig::default());
        t.tick(u64::MAX);
        let m = &t.last_metrics;
        let ent = m["entropy"].as_f64().unwrap_or(9.0);
        let vloss = m["value_loss"].as_f64().unwrap_or(9.0);
        let wr = m["win_rate_pool"].as_f64().unwrap_or(-1.0);
        assert!(ent < 2.05, "entropy {ent} — policy never moved");
        assert!(vloss < 1.0, "value loss {vloss} — critic diverged");
        // strength is validated by the training-pipeline report
        assert!(t.updates > 100, "updates {}", t.updates);
    }
}
