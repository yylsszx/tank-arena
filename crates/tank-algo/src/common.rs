//! Shared training infrastructure: self-play opponent pools, evolutionary
//! fitness evaluation, GAE, PPO minibatch math, 2v2 central state.

use crate::policy::{load_policy, PolicySnapshot};
use serde_json::json;
use std::collections::VecDeque;
use tank_core::config::{ACTIONS, FP_DIM, GameConfig, Mode, OBS_DIM};
use tank_core::league::play_match;
use tank_core::policy::{Policy, RandomPolicy};
use tank_core::rng::Rng;
use tank_core::MatchSim;
use tank_nn::mlp::{Mlp, MlpCache, MlpGrads};

// ---------------------------------------------------------------- self-play

/// Self-play opponent management (PPO / SDSAC / R2D2 / MADDPG / MAPPO).
pub struct SelfPlay {
    pub rng: Rng,
    latest: Option<PolicySnapshot>,
    pool: VecDeque<PolicySnapshot>,
    /// external champion sparring partner (e.g. the GA baseline) — per the
    /// design note "GA 作为其他方案的陪练池".
    pub extra: Option<PolicySnapshot>,
    pub updates: u32,
    pub push_every: u32,
    pub pool_cap: usize,
}

impl SelfPlay {
    pub fn new(seed: u64, push_every: u32, pool_cap: usize) -> SelfPlay {
        SelfPlay {
            rng: Rng::new(seed),
            latest: None,
            pool: VecDeque::new(),
            extra: None,
            updates: 0,
            push_every: push_every.max(1),
            pool_cap: pool_cap.max(1),
        }
    }

    pub fn set_latest(&mut self, snap: PolicySnapshot) {
        self.latest = Some(snap);
    }

    pub fn pool_len(&self) -> usize {
        self.pool.len()
    }

    /// 45% latest self, 25% snapshot pool, 15% script, 15% random.
    /// (Script/random slices diversify the pool — pure self-play against
    /// random-ish snapshots produces almost no hitting signal early on.)
    pub fn spawn_opponent(&mut self) -> Box<dyn Policy> {
        let r = self.rng.f32();
        let from_latest = || {
            self.latest
                .as_ref()
                .and_then(|s| load_policy(s).ok())
                .unwrap_or_else(|| Box::new(crate::rules::ScriptPolicy::new()) as Box<dyn Policy>)
        };
        let from_pool = |i: usize| {
            self.pool
                .get(i)
                .and_then(|s| load_policy(s).ok())
                .unwrap_or_else(|| Box::new(crate::rules::ScriptPolicy::new()) as Box<dyn Policy>)
        };
        if self.pool.is_empty() || self.latest.is_none() {
            if r < 0.7 {
                return from_latest();
            }
            return Box::new(crate::rules::ScriptPolicy::new());
        }
        let has_extra = self.extra.is_some();
        if r < 0.40 {
            from_latest()
        } else if r < 0.50 {
            from_pool(self.rng.below(self.pool.len() as u32) as usize)
        } else if r < 0.85 {
            Box::new(crate::rules::ScriptPolicy::new())
        } else if has_extra && r < 0.95 {
            // external champion (GA) — 10%
            match load_policy(self.extra.as_ref().unwrap()) {
                Ok(p) => p,
                Err(_) => Box::new(crate::rules::ScriptPolicy::new()) as Box<dyn Policy>,
            }
        } else {
            Box::new(RandomPolicy::new())
        }
    }

    /// Call once per training update, AFTER set_latest.
    pub fn maybe_push(&mut self) {
        self.updates += 1;
        if self.updates % self.push_every == 0 {
            if let Some(l) = &self.latest {
                self.pool.push_back(l.clone());
                while self.pool.len() > self.pool_cap {
                    self.pool.pop_front();
                }
            }
        }
    }
}

// ------------------------------------------------- evolutionary evaluation

/// A reference opponent in an evolutionary fitness pool.
#[derive(Clone)]
pub enum RefKind {
    Script,
    Random,
    Snapshot(PolicySnapshot),
    None, // slot unused (pool smaller than 3)
}

#[derive(Clone)]
pub struct EvoPool {
    pub refs: Vec<RefKind>,
}

impl Default for EvoPool {
    fn default() -> Self {
        EvoPool { refs: vec![RefKind::Script, RefKind::Random] }
    }
}

impl EvoPool {
    pub fn spawn(&self, i: usize) -> Box<dyn Policy> {
        match self.refs.get(i).unwrap_or(&RefKind::None) {
            RefKind::Script => Box::new(crate::rules::ScriptPolicy::new()),
            RefKind::Random => Box::new(RandomPolicy::new()),
            RefKind::Snapshot(s) => load_policy(s).unwrap_or_else(|_| Box::new(RandomPolicy::new())),
            RefKind::None => Box::new(crate::rules::ScriptPolicy::new()),
        }
    }
    pub fn label(&self, i: usize) -> String {
        match self.refs.get(i).unwrap_or(&RefKind::None) {
            RefKind::Script => "script".into(),
            RefKind::Random => "random".into(),
            RefKind::Snapshot(s) => s.name.clone(),
            RefKind::None => "-".into(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct FitReport {
    pub fitness: f32,
    pub games: u32,
    pub wins: u32,
    pub draws: u32,
    pub avg_score: f32,
    /// actual simulator steps consumed (for progress accounting)
    pub env_steps: u64,
    /// per-ref win rates (aligned with EvoPool refs)
    pub per_ref_wr: Vec<f32>,
}

/// Evaluate one individual (a policy factory) against the pool.
/// Deterministic given `seed`.
pub fn eval_individual(
    mk: &dyn Fn() -> Box<dyn Policy>,
    pool: &EvoPool,
    matches_per_ref: usize,
    maps: &[usize],
    seed: u64,
    cfg: &GameConfig,
) -> FitReport {
    let mut rep = FitReport::default();
    let mut per_ref_w: Vec<u32> = vec![0; pool.refs.len()];
    let mut per_ref_g: Vec<u32> = vec![0; pool.refs.len()];
    for (ri, _) in pool.refs.iter().enumerate() {
        for m in 0..matches_per_ref {
            let indiv_as_t0 = m % 2 == 0;
            let mut t0: Vec<Box<dyn Policy>> = if indiv_as_t0 {
                vec![mk()]
            } else {
                vec![pool.spawn(ri)]
            };
            let mut t1: Vec<Box<dyn Policy>> = if indiv_as_t0 {
                vec![pool.spawn(ri)]
            } else {
                vec![mk()]
            };
            let map = maps[m % maps.len().max(1)];
            let s = Rng::mix_seed(&[seed, ri as u64, m as u64, 0xE0]);
            let res = play_match(&mut t0, &mut t1, map, s, *cfg);
            let indiv_score = if indiv_as_t0 { res.score[0] } else { res.score[1] };
            let indiv_won = match res.winner {
                Some(w) => (w == 0) == indiv_as_t0,
                None => false,
            };
            rep.games += 1;
            per_ref_g[ri] += 1;
            if indiv_won {
                rep.wins += 1;
                per_ref_w[ri] += 1;
            } else if res.winner.is_none() {
                rep.draws += 1;
            }
            rep.avg_score += indiv_score;
            rep.env_steps += res.steps as u64;
            rep.fitness += indiv_score + if indiv_won { 150.0 } else { 0.0 };
        }
    }
    rep.avg_score /= rep.games.max(1) as f32;
    rep.per_ref_wr = per_ref_w
        .iter()
        .zip(per_ref_g.iter())
        .map(|(w, g)| if *g > 0 { *w as f32 / *g as f32 } else { 0.0 })
        .collect();
    rep
}

// ------------------------------------------------------------------- GAE

/// Generalized advantage estimation over one episode.
/// `values[t]` = V(s_t). Terminal at episode end (time limit = terminal too).
pub fn gae(values: &[f32], rewards: &[f32], gamma: f32, lam: f32) -> (Vec<f32>, Vec<f32>) {
    let n = rewards.len();
    let mut adv = vec![0.0f32; n];
    let mut next_adv = 0.0f32;
    let mut next_v = 0.0f32; // terminal value after the last step
    for t in (0..n).rev() {
        let delta = rewards[t] + gamma * next_v - values[t];
        next_adv = delta + gamma * lam * next_adv;
        adv[t] = next_adv;
        next_v = values[t];
    }
    let ret: Vec<f32> = adv.iter().zip(values.iter()).map(|(a, v)| a + v).collect();
    (adv, ret)
}

// ------------------------------------------------------ PPO minibatch math

pub fn softmax8(logits: &[f32]) -> [f32; 8] {
    let mut maxv = f32::NEG_INFINITY;
    for l in logits {
        if *l > maxv {
            maxv = *l;
        }
    }
    let mut p = [0.0f32; 8];
    let mut sum = 0.0f32;
    for i in 0..8 {
        let e = (logits[i] - maxv).exp();
        p[i] = e;
        sum += e;
    }
    for v in &mut p {
        *v /= sum.max(1e-12);
    }
    p
}

pub fn entropy8(p: &[f32; 8]) -> f32 {
    let mut h = 0.0f32;
    for v in p {
        if *v > 1e-12 {
            h -= v * v.ln();
        }
    }
    h
}

/// One PPO minibatch through the actor. Accumulates grads into `ga`.
/// Returns (policy_loss, value_indep..., approx_kl, mean_entropy).
/// `vf_grads` are for the critic via `samples[].ret`.
#[allow(clippy::too_many_arguments)]
pub fn ppo_minibatch(
    actor: &Mlp,
    ga: &mut MlpGrads,
    samples: &[PpoSample],
    clip: f32,
    ent_coef: f32,
) -> (f32, f32, f32) {
    let b = samples.len() as f32;
    let mut cache = MlpCache::default();
    let mut pol_loss = 0.0f32;
    let mut kl_sum = 0.0f32;
    let mut ent_sum = 0.0f32;
    for s in samples {
        let logits = actor.forward(&s.obs, &mut cache);
        let mut l8 = [0.0f32; 8];
        l8.copy_from_slice(&logits);
        let p = softmax8(&l8);
        let logp_new = p[s.a as usize].ln();
        let ratio = (logp_new - s.logp_old).exp();
        let ent = entropy8(&p);
        ent_sum += ent;
        // gradient of the surrogate wrt logp_new (mean over batch)
        // unclipped branch: d/dlogp [−ratio·A] = −ratio·A ; if clipped wins, 0
        let g1 = ratio * s.adv;
        let g2 = ratio.clamp(1.0 - clip, 1.0 + clip) * s.adv;
        let use_unclipped = g1 <= g2; // minimize: we take the max of the two losses
        let d_surrogate = if use_unclipped { -ratio * s.adv } else { 0.0 };
        // entropy: L += −ent_coef·H → dL/dH = −ent_coef; dH/dlogit_k = −p_k(logp_k + H)
        // dL/dlogit_k from entropy = −ent_coef · (−p_k(log p_k + H)) = ent_coef·p_k(log p_k + H)
        let mut dy = [0.0f32; 8];
        for k in 0..8 {
            let pk = p[k];
            let lpk = if pk > 1e-12 { pk.ln() } else { -20.0 };
            // dL/dlogit_k = dL/dlogp_a · (δ_ka − p_k) + ent_term
            let delta = if k == s.a as usize { 1.0 } else { 0.0 };
            dy[k] = (d_surrogate * (delta - pk) + ent_coef * pk * (lpk + ent)) / b;
        }
        actor.backward(&cache, &dy, ga);
        // metrics
        pol_loss += -g1.min(g2) / b;
        kl_sum += (s.logp_old - logp_new);
    }
    let approx_kl = kl_sum / b;
    let mean_ent = ent_sum / b;
    (pol_loss, approx_kl, mean_ent)
}

/// Critic minibatch: MSE on returns. Accumulates into `gc`.
pub fn critic_minibatch(critic: &Mlp, gc: &mut MlpGrads, samples: &[PpoSample]) -> f32 {
    let b = samples.len() as f32;
    let mut cache = MlpCache::default();
    let mut loss = 0.0f32;
    for s in samples {
        let v = critic.forward(&s.obs, &mut cache);
        let err = v[0] - s.ret;
        loss += err * err / b;
        let dy = [2.0 * err / b];
        critic.backward(&cache, &dy, gc);
    }
    loss
}

#[derive(Clone)]
pub struct PpoSample {
    pub obs: Vec<f32>,
    pub a: u8,
    pub logp_old: f32,
    pub adv: f32,
    pub ret: f32,
}

/// Normalize advantages over a set (in place).
pub fn norm_adv(samples: &mut [PpoSample]) {
    let n = samples.len() as f32;
    if n < 2.0 {
        return;
    }
    let mean = samples.iter().map(|s| s.adv).sum::<f32>() / n;
    let var = samples.iter().map(|s| (s.adv - mean) * (s.adv - mean)).sum::<f32>() / n;
    let std = var.sqrt().max(1e-6);
    for s in samples.iter_mut() {
        s.adv = (s.adv - mean) / std;
    }
}

// ------------------------------------------------------- 2v2 central state

/// Centralized global state for CTDE critics: 4 tanks × 10 dims = 40.
pub fn central_x(sim: &MatchSim) -> Vec<f32> {
    let mut x = Vec::with_capacity(40);
    for t in &sim.tanks {
        let (hs, hc) = t.hull.sin_cos();
        let (ts, tc) = t.turret.sin_cos();
        x.push(t.x / 100.0);
        x.push(t.y / 100.0);
        x.push(hs);
        x.push(hc);
        x.push(ts);
        x.push(tc);
        x.push(t.hp / 100.0);
        x.push(t.ammo as f32 / 24.0);
        x.push(t.reload as f32 / 22.0);
        x.push(if t.alive { 1.0 } else { 0.0 });
    }
    x
}

/// Quick deterministic evaluation of one snapshot vs script.
pub fn quick_eval_vs_script(
    snap: &PolicySnapshot,
    games: u32,
    seed: u64,
    cfg: &GameConfig,
) -> f32 {
    let mut wins = 0u32;
    for g in 0..games {
        let indiv_as_t0 = g % 2 == 0;
        let mut t0: Vec<Box<dyn Policy>> = if indiv_as_t0 {
            vec![load_policy(snap).unwrap_or_else(|_| Box::new(RandomPolicy::new()))]
        } else {
            vec![Box::new(crate::rules::ScriptPolicy::new())]
        };
        let mut t1: Vec<Box<dyn Policy>> = if indiv_as_t0 {
            vec![Box::new(crate::rules::ScriptPolicy::new())]
        } else {
            vec![load_policy(snap).unwrap_or_else(|_| Box::new(RandomPolicy::new()))]
        };
        let map = (g as usize) % 3;
        let s = Rng::mix_seed(&[seed, g as u64, 0x5C21]);
        let res = play_match(&mut t0, &mut t1, map, s, *cfg);
        let won = match res.winner {
            Some(w) => (w == 0) == indiv_as_t0,
            None => false,
        };
        if won {
            wins += 1;
        }
    }
    wins as f32 / games as f32
}

/// Empty helper for reports.
pub fn fp_json(fp: &[f32; FP_DIM]) -> serde_json::Value {
    json!(fp.to_vec())
}

pub const OBS: usize = OBS_DIM;
pub const N_ACTS: u8 = ACTIONS;

// ----------------------------------------------------- 2v2 self-play pools

/// Team-level self-play for MADDPG / MAPPO: the pool stores whole-team
/// snapshots; opponents mix latest-self / old-self / script-team / random.
pub struct TeamSelfPlay {
    pub rng: Rng,
    latest: Option<PolicySnapshot>,
    pool: VecDeque<PolicySnapshot>,
    pub updates: u32,
    pub push_every: u32,
    pub pool_cap: usize,
}

impl TeamSelfPlay {
    pub fn new(seed: u64, push_every: u32, pool_cap: usize) -> Self {
        TeamSelfPlay {
            rng: Rng::new(seed),
            latest: None,
            pool: VecDeque::new(),
            updates: 0,
            push_every: push_every.max(1),
            pool_cap: pool_cap.max(1),
        }
    }

    pub fn set_latest(&mut self, snap: PolicySnapshot) {
        self.latest = Some(snap);
    }

    pub fn pool_len(&self) -> usize {
        self.pool.len()
    }

    /// 50% latest self, 25% old snapshot, 12.5% script, 12.5% random.
    pub fn spawn_team(&mut self) -> Vec<Box<dyn Policy>> {
        let r = self.rng.f32();
        let team: Vec<Box<dyn Policy>> = if r < 0.5 {
            match &self.latest {
                Some(s) => match crate::policy::load_policy_slot(s, 0)
                    .ok()
                    .zip(crate::policy::load_policy_slot(s, 1).ok())
                {
                    Some((a, b)) => vec![a, b],
                    None => vec![
                        Box::new(crate::rules::ScriptPolicy::new()),
                        Box::new(crate::rules::ScriptPolicy::new()),
                    ],
                },
                None => vec![
                    Box::new(crate::rules::ScriptPolicy::new()),
                    Box::new(crate::rules::ScriptPolicy::new()),
                ],
            }
        } else if r < 0.75 && !self.pool.is_empty() {
            let i = self.rng.below(self.pool.len() as u32) as usize;
            match crate::policy::load_policy_slot(&self.pool[i], 0)
                .ok()
                .zip(crate::policy::load_policy_slot(&self.pool[i], 1).ok())
            {
                Some((a, b)) => vec![a, b],
                None => vec![
                    Box::new(crate::rules::ScriptPolicy::new()),
                    Box::new(crate::rules::ScriptPolicy::new()),
                ],
            }
        } else if r < 0.875 {
            vec![
                Box::new(crate::rules::ScriptPolicy::new()),
                Box::new(crate::rules::ScriptPolicy::new()),
            ]
        } else {
            vec![Box::new(RandomPolicy::new()), Box::new(RandomPolicy::new())]
        };
        team
    }

    pub fn maybe_push(&mut self) {
        self.updates += 1;
        if self.updates % self.push_every == 0 {
            if let Some(l) = &self.latest {
                self.pool.push_back(l.clone());
                while self.pool.len() > self.pool_cap {
                    self.pool.pop_front();
                }
            }
        }
    }
}

/// Quick eval of a 2v2 snapshot vs a script team.
pub fn quick_eval_vs_script_team(snap: &PolicySnapshot, games: u32, seed: u64, cfg: &GameConfig) -> f32 {
    let mut wins = 0u32;
    for g in 0..games {
        let indiv_as_t0 = g % 2 == 0;
        let mk = |slot| {
            crate::policy::load_policy_slot(snap, slot)
                .unwrap_or_else(|_| Box::new(RandomPolicy::new()) as Box<dyn Policy>)
        };
        let mut t0: Vec<Box<dyn Policy>> = if indiv_as_t0 {
            vec![mk(0), mk(1)]
        } else {
            vec![Box::new(crate::rules::ScriptPolicy::new()), Box::new(crate::rules::ScriptPolicy::new())]
        };
        let mut t1: Vec<Box<dyn Policy>> = if indiv_as_t0 {
            vec![Box::new(crate::rules::ScriptPolicy::new()), Box::new(crate::rules::ScriptPolicy::new())]
        } else {
            vec![mk(0), mk(1)]
        };
        let map = (g as usize) % 3;
        let s = Rng::mix_seed(&[seed, g as u64, 0x7E4A]);
        let res = play_match(&mut t0, &mut t1, map, s, *cfg);
        let won = match res.winner {
            Some(w) => (w == 0) == indiv_as_t0,
            None => false,
        };
        if won {
            wins += 1;
        }
    }
    wins as f32 / games as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gae_hand_check() {
        // values [1,2], rewards [1,1], terminal end; γ=0.5, λ=0.5
        let (adv, ret) = gae(&[1.0, 2.0], &[1.0, 1.0], 0.5, 0.5);
        // t=1: δ = 1 + .5·0 − 2 = −1 → adv1 = −1; ret1 = −1 + 2 = 1
        // t=0: δ = 1 + .5·V(s1)=1+.5·2−1=1; adv0 = 1 + .25·(−1) = 0.75; ret0 = 1.75
        assert!((adv[1] - (-1.0)).abs() < 1e-5, "{adv:?}");
        assert!((ret[1] - 1.0).abs() < 1e-5, "{ret:?}");
        assert!((adv[0] - 0.75).abs() < 1e-5, "{adv:?}");
        assert!((ret[0] - 1.75).abs() < 1e-5, "{ret:?}");
    }

    #[test]
    fn selfplay_pool_capped() {
        let mut sp = SelfPlay::new(7, 1, 3);
        let snap = PolicySnapshot::script();
        for i in 0..6 {
            sp.set_latest(snap.clone());
            sp.maybe_push();
            let _ = i;
        }
        assert!(sp.pool_len() <= 3);
    }

    #[test]
    fn ppo_minibatch_gradient_sanity() {
        // policy loss must decrease when applying its gradient
        use tank_core::rng::Rng;
        use tank_nn::adam::Adam;
        let mut rng = Rng::new(3);
        let mut actor = Mlp::new(&[OBS, 64, 8], &[tank_nn::dense::Act::Tanh, tank_nn::dense::Act::Linear], &mut rng);
        let samples: Vec<PpoSample> = (0..16)
            .map(|i| {
                let obs: Vec<f32> = (0..OBS).map(|k| ((k * 7 + i * 13) % 23) as f32 / 23.0 - 0.5).collect();
                PpoSample {
                    obs,
                    a: (i % 8) as u8,
                    logp_old: -(8.0f32.ln()),
                    adv: if i % 2 == 0 { 0.7 } else { -0.4 },
                    ret: 0.1,
                }
            })
            .collect();
        let measure = |a: &Mlp| -> f32 {
            let mut ga = MlpGrads::zeros(a);
            let (l, _, _) = ppo_minibatch(a, &mut ga, &samples, 0.2, 0.01);
            l
        };
        let l0 = measure(&actor);
        let mut adam = Adam::new(actor.n_params(), 0.05);
        for _ in 0..80 {
            let mut ga = MlpGrads::zeros(&actor);
            ppo_minibatch(&actor, &mut ga, &samples, 0.2, 0.01);
            let mut gflat = vec![];
            for g in &ga.layers {
                gflat.extend(g.dw.iter().copied());
                gflat.extend(g.db.iter().copied());
            }
            let mut p = actor.params();
            adam.step(&mut p, &gflat);
            actor.set_params(&p);
        }
        let l1 = measure(&actor);
        assert!(l1 < l0, "policy loss did not decrease: {l0:.5} → {l1:.5}");
    }
}
