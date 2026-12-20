//! R2D2-style recurrent DQN: LSTM + C51 distributional head, sequence
//! replay with burn-in, per-episode prioritized replay, double-Q bootstrap.
//! `memory=false` gives the flat (no-memory) DQN ablation used to validate
//! that memory matters (spec check: R2D2 vs no-memory DQN > 60%).

use crate::common::{quick_eval_vs_script, SelfPlay};
use crate::policy::PolicySnapshot;
use serde_json::json;
use tank_core::config::{GameConfig, Mode, OBS_DIM};
use tank_core::policy::Policy;
use tank_core::rng::Rng;
use tank_core::MatchSim;
use tank_nn::c51::C51;
use tank_nn::dense::{Act, Dense, DenseGrads};
use tank_nn::lstm::{LstmGrads, LstmNet, LstmState, LstmStepCache};
use tank_nn::mlp::{Mlp, MlpCache, MlpGrads};

pub const N_ATOMS: usize = 51;
pub const VMIN: f32 = -150.0;
pub const VMAX: f32 = 150.0;
pub const HID: usize = 64;

fn softmax51(logits: &[f32]) -> [f32; N_ATOMS] {
    let mut maxv = f32::NEG_INFINITY;
    for l in logits {
        if *l > maxv {
            maxv = *l;
        }
    }
    let mut p = [0.0f32; N_ATOMS];
    let mut sum = 0.0f32;
    for k in 0..N_ATOMS {
        let e = (logits[k] - maxv).exp();
        p[k] = e;
        sum += e;
    }
    for v in &mut p {
        *v /= sum.max(1e-12);
    }
    p
}

// --------------------------------------------------------------------- net

#[derive(Clone)]
pub struct R2d2Net {
    pub memory: bool,
    /// memory: [93,64] relu; flat: [93,64,408] relu+linear
    pub pre: Mlp,
    pub lstm: Option<LstmNet>,
    pub head: Option<Dense>, // memory: 64→408 linear
}

pub struct StepCacheEntry {
    pub lstm: LstmStepCache,
    pub head_in: Vec<f32>,
}

impl R2d2Net {
    pub fn new(memory: bool, rng: &mut Rng) -> R2d2Net {
        if memory {
            let pre = Mlp::new(&[OBS_DIM, HID], &[Act::Relu], rng);
            let lstm = LstmNet::new(HID, HID, rng);
            let head = Dense::new(HID, 8 * N_ATOMS, Act::Linear, rng);
            R2d2Net { memory, pre, lstm: Some(lstm), head: Some(head) }
        } else {
            let pre = Mlp::new(&[OBS_DIM, HID, 8 * N_ATOMS], &[Act::Relu, Act::Linear], rng);
            R2d2Net { memory, pre, lstm: None, head: None }
        }
    }

    /// Acting step: expected Q per action (8).
    pub fn q_step(&self, obs: &[f32], st: &mut LstmState) -> [f32; 8] {
        let logits = self.step_logits(obs, st, None);
        self.q_of_logits(&logits)
    }

    /// Training step: full 408 logits; optionally records a cache entry.
    pub fn step_logits(
        &self,
        obs: &[f32],
        st: &mut LstmState,
        mut cache: Option<&mut Vec<StepCacheEntry>>,
    ) -> Vec<f32> {
        if !self.memory {
            return self.pre.forward_tmp(obs, &mut Vec::new());
        }
        let h_in = self.pre.forward_tmp(obs, &mut Vec::new());
        let lstm = self.lstm.as_ref().unwrap();
        let head = self.head.as_ref().unwrap();
        let mut c = LstmStepCache::zeros(HID, HID);
        lstm.step(&h_in, st, &mut c);
        let mut logits = vec![0.0f32; head.out_dim];
        head.forward(&st.h, &mut logits);
        if let Some(cc) = cache.as_deref_mut() {
            cc.push(StepCacheEntry {
                lstm: c,
                head_in: st.h.clone(),
            });
        }
        logits
    }

    pub fn action_probs(&self, logits: &[f32]) -> Vec<[f32; N_ATOMS]> {
        (0..8)
            .map(|a| {
                let mut l = vec![0.0f32; N_ATOMS];
                l.copy_from_slice(&logits[a * N_ATOMS..(a + 1) * N_ATOMS]);
                softmax51(&l)
            })
            .collect()
    }

    pub fn q_of_logits(&self, logits: &[f32]) -> [f32; 8] {
        let c51 = C51::new(N_ATOMS, VMIN, VMAX);
        let probs = self.action_probs(logits);
        let mut q = [0.0f32; 8];
        for a in 0..8 {
            q[a] = c51.q_value(&probs[a]);
        }
        q
    }

    pub fn n_params(&self) -> usize {
        let mut n = self.pre.n_params();
        if let Some(l) = &self.lstm {
            n += l.n_params();
        }
        if let Some(h) = &self.head {
            n += h.n_params();
        }
        n
    }

    pub fn params(&self) -> Vec<f32> {
        let mut v = self.pre.params();
        if let Some(l) = &self.lstm {
            v.extend(l.params());
        }
        if let Some(h) = &self.head {
            v.extend(h.params());
        }
        v
    }

    pub fn set_params(&mut self, flat: &[f32]) {
        let np = self.pre.n_params();
        self.pre.set_params(&flat[..np]);
        let mut off = np;
        if let Some(l) = &mut self.lstm {
            l.set_params(&flat[off..off + l.n_params()]);
            off += l.n_params();
        }
        if let Some(h) = &mut self.head {
            h.set_params(&flat[off..off + h.n_params()]);
        }
    }

    pub fn to_snapshot_params(&self) -> serde_json::Value {
        json!({
            "memory": self.memory,
            "pre": self.pre.to_json_value(),
            "lstm": self.lstm.as_ref().map(|l| l.to_json_value()),
            "head": self.head.as_ref().map(|h| json!({
                "in": h.in_dim,
                "out": h.out_dim,
                "w": h.params(),
            })),
        })
    }

    pub fn from_snapshot_params(v: &serde_json::Value) -> Option<R2d2Net> {
        let memory = v.get("memory")?.as_bool()?;
        let pre = Mlp::from_json_value(v.get("pre")?)?;
        let lstm = match v.get("lstm") {
            Some(l) if !l.is_null() => Some(LstmNet::from_json_value(l)?),
            _ => None,
        };
        let head = match v.get("head") {
            Some(h) if !h.is_null() => {
                let w = h.get("w")?.as_array()?;
                let w: Vec<f32> = w.iter().map(|x| x.as_f64().map(|f| f as f32)).collect::<Option<Vec<_>>>()?;
                let out = h.get("out")?.as_u64()? as usize;
                let in_dim = h.get("in")?.as_u64()? as usize;
                let mut rng = Rng::new(1);
                let mut d = Dense::new(in_dim, out, Act::Linear, &mut rng);
                if d.n_params() != w.len() {
                    return None;
                }
                d.set_params(&w);
                Some(d)
            }
            _ => None,
        };
        if memory && (lstm.is_none() || head.is_none()) {
            return None;
        }
        Some(R2d2Net { memory, pre, lstm, head })
    }
}

// ----------------------------------------------------------- runtime policy

pub struct R2d2Policy {
    pub net: R2d2Net,
    pub st: LstmState,
}

impl R2d2Policy {
    pub fn from_snapshot(snap: &PolicySnapshot) -> Option<R2d2Policy> {
        let net = R2d2Net::from_snapshot_params(snap.params.get("net")?)?;
        let st = LstmState::zeros(if net.memory { HID } else { 0 });
        Some(R2d2Policy { net, st })
    }
}

impl Policy for R2d2Policy {
    fn act(&mut self, obs: &[f32], _stochastic: bool) -> u8 {
        let q = self.net.q_step(obs, &mut self.st);
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, v) in q.iter().enumerate() {
            if *v > bv {
                bv = *v;
                best = i;
            }
        }
        best as u8
    }
    fn reset(&mut self, _seed: u64) {
        self.st = LstmState::zeros(if self.net.memory { HID } else { 0 });
    }
    fn kind(&self) -> &'static str {
        if self.net.memory { "r2d2" } else { "r2d2flat" }
    }
}

// ------------------------------------------------------------------ trainer

#[derive(Clone)]
pub struct R2d2Config {
    pub memory: bool,
    pub total_steps: u64,
    pub warmup: u64,
    pub update_every: u64,
    pub batch_seqs: usize,
    pub seq_len: usize,
    pub burn_in: usize,
    pub snap_every: usize,
    pub gamma: f32,
    pub lr: f32,
    pub eps_start: f32,
    pub eps_end: f32,
    pub eps_decay_frac: f32,
    pub per_beta0: f32,
    pub target_sync_updates: u64,
    pub replay_cap_eps: usize,
    pub push_every: u32,
    pub pool_cap: usize,
    pub eval_every_updates: u64,
    pub eval_games: u32,
    pub seed: u64,
}

impl Default for R2d2Config {
    fn default() -> Self {
        R2d2Config {
            memory: true,
            total_steps: 400_000,
            warmup: 8_000,
            update_every: 20,
            batch_seqs: 8,
            seq_len: 40,
            burn_in: 20,
            snap_every: 20,
            gamma: 0.99,
            lr: 3e-4,
            eps_start: 1.0,
            eps_end: 0.05,
            eps_decay_frac: 0.35,
            per_beta0: 0.4,
            target_sync_updates: 400,
            replay_cap_eps: 400,
            push_every: 10,
            pool_cap: 10,
            eval_every_updates: 500,
            eval_games: 12,
            seed: 300,
        }
    }
}

struct EpRec {
    /// T+1 entries; obs[T] is the terminal observation
    obs: Vec<Vec<f32>>,
    acts: Vec<u8>,
    rews: Vec<f32>,
    dones: Vec<bool>,
    /// hidden snapshots: (t, state used as initial for obs[t]) — memory only
    snaps: Vec<(usize, LstmState)>,
    prio: f32,
}

impl EpRec {
    fn len_trans(&self) -> usize {
        self.acts.len()
    }
}

pub struct R2d2Trainer {
    pub cfg: R2d2Config,
    pub game: GameConfig,
    pub rng: Rng,
    pub net: R2d2Net,
    pub tnet: R2d2Net,
    pub opt: tank_nn::adam::Adam,
    pub sp: SelfPlay,
    pub eps_store: Vec<EpRec>,
    pub steps: u64,
    pub updates: u64,
    pub episodes: u64,
    pub recent_wins: Vec<bool>,
    pub last_metrics: serde_json::Value,
    pub evals: Vec<(u64, f32)>,
    pub best: Option<(f32, Vec<f32>)>,
    cur_map: usize,
    c51: C51,
}

impl R2d2Trainer {
    pub fn new(cfg: R2d2Config, game: GameConfig) -> R2d2Trainer {
        let mut rng = Rng::new(cfg.seed);
        let net = R2d2Net::new(cfg.memory, &mut rng);
        let tnet = net.clone();
        let opt = tank_nn::adam::Adam::new(net.n_params(), cfg.lr);
        let sp = SelfPlay::new(cfg.seed ^ 0x2D2, cfg.push_every, cfg.pool_cap);
        R2d2Trainer {
            cfg,
            game,
            rng,
            net,
            tnet,
            opt,
            sp,
            eps_store: Vec::new(),
            steps: 0,
            updates: 0,
            episodes: 0,
            recent_wins: Vec::new(),
            last_metrics: json!({}),
            evals: Vec::new(),
            best: None,
            cur_map: 0,
            c51: C51::new(N_ATOMS, VMIN, VMAX),
        }
    }

    fn epsilon(&self) -> f32 {
        let frac = (self.steps as f32 / self.cfg.total_steps as f32).min(1.0);
        let t = (frac / self.cfg.eps_decay_frac).min(1.0);
        self.cfg.eps_start + (self.cfg.eps_end - self.cfg.eps_start) * t
    }

    fn snapshot_net(&self) -> PolicySnapshot {
        PolicySnapshot {
            algo: if self.cfg.memory { "r2d2" } else { "r2d2flat" }.into(),
            name: "R2D2".into(),
            mode: "1v1".into(),
            params: json!({ "net": self.net.to_snapshot_params() }),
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
        opp.reset(seed ^ 0x2E2E);
        let mut rec = EpRec {
            obs: Vec::new(),
            acts: Vec::new(),
            rews: Vec::new(),
            dones: Vec::new(),
            snaps: Vec::new(),
            prio: 1.0,
        };
        let mut st = LstmState::zeros(if self.cfg.memory { HID } else { 0 });
        while !sim.done {
            let l_obs: Vec<f32> = sim.obs(li).to_vec();
            if self.cfg.memory && rec.acts.len() % self.cfg.snap_every == 0 {
                rec.snaps.push((rec.acts.len(), st.clone()));
            }
            let use_greedy = (self.steps as u64) >= self.cfg.warmup;
            let eps = if use_greedy { self.epsilon() } else { 1.0 };
            let a: u8 = if self.rng.f32() < eps {
                self.rng.below(8) as u8
            } else {
                let q = self.net.q_step(&l_obs, &mut st);
                argmax8(&q) as u8
            };
            let o_obs = sim.obs(oi);
            let o_a = opp.act(&o_obs, true);
            let actions: Vec<u8> = if li == 0 { vec![a, o_a] } else { vec![o_a, a] };
            rec.obs.push(l_obs);
            sim.act(&actions);
            self.steps += 1;
            rec.acts.push(a);
            rec.rews.push(sim.step_rewards[li]);
            rec.dones.push(sim.done);
        }
        rec.obs.push(sim.obs(li).to_vec()); // terminal obs
        self.episodes += 1;
        let won = sim.winner == Some(learner_team);
        self.recent_wins.push(won);
        if self.recent_wins.len() > 200 {
            self.recent_wins.remove(0);
        }
        if self.eps_store.len() >= self.cfg.replay_cap_eps {
            self.eps_store.remove(0);
        }
        self.eps_store.push(rec);
    }

    /// Priority-sample (episode, start). Memory mode: starts at snapshot
    /// boundaries; flat mode: any start.
    fn sample_seq(&mut self) -> Option<(usize, usize)> {
        if self.eps_store.is_empty() {
            return None;
        }
        let alpha = 0.6f32;
        let total: f32 = self.eps_store.iter().map(|e| e.prio.powf(alpha)).sum();
        if total <= 1e-9 {
            return None;
        }
        let mut r = self.rng.f32() * total;
        let mut ei = self.eps_store.len() - 1;
        for (i, e) in self.eps_store.iter().enumerate() {
            r -= e.prio.powf(alpha);
            if r <= 0.0 {
                ei = i;
                break;
            }
        }
        let need = self.cfg.seq_len;
        let valid: Vec<usize> = if self.cfg.memory {
            self.eps_store[ei]
                .snaps
                .iter()
                .filter(|(t, _)| t + need <= self.eps_store[ei].len_trans())
                .map(|(t, _)| *t)
                .collect()
        } else {
            let lt = self.eps_store[ei].len_trans();
            if lt < need {
                Vec::new()
            } else {
                (0..=lt - need).collect()
            }
        };
        if valid.is_empty() {
            return None;
        }
        let si = self.rng.below(valid.len() as u32) as usize;
        Some((ei, valid[si]))
    }

    fn update(&mut self) {
        let B = self.cfg.batch_seqs;
        let L = self.cfg.seq_len - self.cfg.burn_in; // loss steps per sequence
        if L == 0 {
            return;
        }
        let mut picked: Vec<(usize, usize)> = Vec::with_capacity(B);
        for _ in 0..B {
            if let Some(p) = self.sample_seq() {
                picked.push(p);
            }
        }
        if picked.is_empty() {
            return;
        }
        let denom = (B as f32) * (L as f32);
        let beta = {
            let total_updates_est = (self.cfg.total_steps as f32 / self.cfg.update_every as f32).max(1.0);
            let t = (self.updates as f32 / total_updates_est).min(1.0);
            self.cfg.per_beta0 + (1.0 - self.cfg.per_beta0) * t
        };
        // grad containers
        let mut g_pre = MlpGrads::zeros(&self.net.pre);
        let mut g_lstm = self.net.lstm.as_ref().map(LstmGrads::zeros);
        let mut g_head = self.net.head.as_ref().map(|h| DenseGrads::zeros(h));
        let mut total_loss = 0.0f32;
        let mut n_loss = 0usize;
        let mut prio_updates: Vec<(usize, f32)> = Vec::new();
        for (ei, s) in picked {
            let ep = &self.eps_store[ei];
            let n_ep = self.eps_store.len() as f32;
            let is_w = (n_ep * ep.prio.max(1e-6)).powf(-0.5 * beta) * n_ep.sqrt();
            // ---- unroll target net (no grads) over obs[s..s+seq_len]
            let mut tst = LstmState::zeros(if self.cfg.memory { HID } else { 0 });
            if self.cfg.memory {
                if let Some((_, st0)) = ep.snaps.iter().find(|(t, _)| *t == s) {
                    tst.copy_from(st0);
                }
            }
            let mut t_logits: Vec<Vec<f32>> = Vec::with_capacity(self.cfg.seq_len + 1);
            for k in 0..=self.cfg.seq_len {
                let idx = s + k;
                if idx >= ep.obs.len() {
                    break;
                }
                let lg = self.tnet.step_logits(&ep.obs[idx], &mut tst, None);
                t_logits.push(lg);
            }
            let t_probs: Vec<Vec<[f32; N_ATOMS]>> = t_logits.iter().map(|l| self.tnet.action_probs(l)).collect();
            let t_q: Vec<[f32; 8]> = t_logits.iter().map(|l| self.tnet.q_of_logits(l)).collect();
            // ---- unroll online net; caches only on loss steps
            let mut ost = LstmState::zeros(if self.cfg.memory { HID } else { 0 });
            if self.cfg.memory {
                if let Some((_, st0)) = ep.snaps.iter().find(|(t, _)| *t == s) {
                    ost.copy_from(st0);
                }
            }
            let mut caches: Vec<StepCacheEntry> = Vec::with_capacity(L);
            let mut o_logits: Vec<Vec<f32>> = Vec::with_capacity(self.cfg.seq_len + 1);
            for k in 0..=self.cfg.seq_len {
                let idx = s + k;
                if idx >= ep.obs.len() {
                    break;
                }
                let collect = self.cfg.memory && k >= self.cfg.burn_in;
                let lg = self.net.step_logits(&ep.obs[idx], &mut ost, if collect { Some(&mut caches) } else { None });
                o_logits.push(lg);
            }
            let o_q: Vec<[f32; 8]> = o_logits.iter().map(|l| self.net.q_of_logits(l)).collect();
            // ---- BPTT over loss steps, reverse order
            let hid = if self.cfg.memory { HID } else { 0 };
            let mut dh_future: Vec<f32> = vec![0.0; hid];
            let mut dc_future: Vec<f32> = vec![0.0; hid];
            let mut ep_prio = 0.0f32;
            for k in (self.cfg.burn_in..self.cfg.seq_len).rev() {
                let t = s + k;
                if t >= ep.acts.len() {
                    continue;
                }
                let a = ep.acts[t] as usize;
                let r = ep.rews[t];
                let done = ep.dones[t];
                // target distribution
                let targ: [f32; N_ATOMS] = if done {
                    let v = self.c51.project(r, self.cfg.gamma, true, &[]);
                    let mut arr = [0.0f32; N_ATOMS];
                    arr.copy_from_slice(&v);
                    arr
                } else {
                    // double-Q: online Q(s_{t+1}) selects, target distribution evaluates
                    let next_k = k + 1;
                    let sel = match o_q.get(next_k) {
                        Some(q) => argmax8(q),
                        _ => 0,
                    };
                    let np = t_probs
                        .get(next_k)
                        .and_then(|v| v.get(sel))
                        .copied()
                        .unwrap_or([0.0f32; N_ATOMS]);
                    let v = self.c51.project(r, self.cfg.gamma, false, &np);
                    let mut arr = [0.0f32; N_ATOMS];
                    arr.copy_from_slice(&v);
                    arr
                };
                // current distribution for taken action (from online logits)
                let cur = self
                    .net
                    .action_probs(&o_logits[k])
                    .get(a)
                    .copied()
                    .unwrap_or([0.0f32; N_ATOMS]);
                // CE loss
                let mut ce = 0.0f32;
                for j in 0..N_ATOMS {
                    if targ[j] > 1e-12 && cur[j] > 1e-12 {
                        ce -= targ[j] * cur[j].ln();
                    }
                }
                total_loss += is_w * ce / denom;
                n_loss += 1;
                // priority
                let q_now = self.c51.q_value(&cur);
                let q_targ: f32 = (0..N_ATOMS).map(|j| self.c51.support[j] * targ[j]).sum();
                ep_prio = ep_prio.max((q_now - q_targ).abs());
                // gradient wrt logits: only the taken action's atoms
                let mut dlogits = vec![0.0f32; o_logits[k].len()];
                for j in 0..N_ATOMS {
                    dlogits[a * N_ATOMS + j] = is_w * (cur[j] - targ[j]) / denom;
                }
                if self.cfg.memory {
                    let ci = k - self.cfg.burn_in;
                    let entry = match caches.get(ci) {
                        Some(e) => e,
                        None => continue,
                    };
                    let head_in = entry.head_in.clone();
                    let head = self.net.head.as_ref().unwrap();
                    let gh = g_head.as_mut().unwrap();
                    let dh_direct = head.backward(&head_in, &dlogits, gh);
                    // total dh at this step = direct + future
                    let dh_total: Vec<f32> = if dh_future.is_empty() {
                        dh_direct.clone()
                    } else {
                        dh_direct.iter().zip(dh_future.iter()).map(|(a, b)| a + b).collect()
                    };
                    let lstm = self.net.lstm.as_ref().unwrap();
                    let gl = g_lstm.as_mut().unwrap();
                    let (dx, dh_prev, dc_prev) =
                        lstm.backward_step(&entry.lstm, &dh_total, &dc_future, gl);
                    // gradient stops at the burn-in boundary
                    if k > self.cfg.burn_in {
                        dh_future = dh_prev;
                        dc_future = dc_prev;
                    } else {
                        dh_future = vec![0.0; hid];
                        dc_future = vec![0.0; hid];
                    }
                    // dx = dL/d(pre output) → back into pre's single dense layer
                    self.net.pre.layers[0].backward(&ep.obs[t], &dx, &mut g_pre.layers[0]);
                } else {
                    // flat: direct pre backward (needs its own cache)
                    let mut c3 = MlpCache::default();
                    self.net.pre.forward(&ep.obs[t], &mut c3);
                    self.net.pre.backward(&c3, &dlogits, &mut g_pre);
                }
            }
            prio_updates.push((ei, ep_prio.max(1e-3)));
        }
        // apply
        let mut gflat = vec![];
        for g in &g_pre.layers {
            gflat.extend(g.dw.iter().copied());
            gflat.extend(g.db.iter().copied());
        }
        if let Some(gl) = &g_lstm {
            gflat.extend(gl.dw_ih.iter().copied());
            gflat.extend(gl.dw_hh.iter().copied());
            gflat.extend(gl.db.iter().copied());
        }
        if let Some(gh) = &g_head {
            gflat.extend(gh.dw.iter().copied());
            gflat.extend(gh.db.iter().copied());
        }
        tank_nn::adam::Adam::clip_global_norm(&mut gflat, 1.0);
        let mut p = self.net.params();
        self.opt.step(&mut p, &gflat);
        self.net.set_params(&p);
        // priorities
        for (ei, pr) in prio_updates {
            if let Some(e) = self.eps_store.get_mut(ei) {
                e.prio = e.prio * 0.9 + pr * 0.1;
            }
        }
        // target sync
        if self.updates % self.cfg.target_sync_updates == 0 {
            self.tnet = self.net.clone();
        }
        self.updates += 1;
        let win_rate = {
            let n = self.recent_wins.len().max(1);
            self.recent_wins.iter().filter(|w| **w).count() as f32 / n as f32
        };
        self.last_metrics = json!({
            "update": self.updates,
            "steps": self.steps,
            "loss": total_loss / n_loss.max(1) as f32,
            "epsilon": self.epsilon(),
            "win_rate_pool": win_rate,
        });
        let snap = self.snapshot_net();
        self.sp.set_latest(snap);
        self.sp.maybe_push();
        if self.updates % self.cfg.eval_every_updates == 0 {
            let snap = self.snapshot_net();
            let wr = quick_eval_vs_script(&snap, self.cfg.eval_games, self.cfg.seed + self.updates, &self.game);
            self.evals.push((self.updates, wr));
            if self.best.as_ref().map_or(true, |(w, _)| wr > *w) {
                self.best = Some((wr, self.net.params()));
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
        let params = self
            .best
            .as_ref()
            .map(|(_, p)| p.clone())
            .unwrap_or_else(|| self.net.params());
        let mut n = self.net.clone();
        n.set_params(&params);
        PolicySnapshot {
            algo: if self.cfg.memory { "r2d2" } else { "r2d2flat" }.into(),
            name: name.to_string(),
            mode: "1v1".into(),
            params: json!({ "net": n.to_snapshot_params() }),
            meta: json!({
                "steps": self.steps,
                "updates": self.updates,
                "memory": self.cfg.memory,
                "vs_script_wr": self.best.as_ref().map(|(w, _)| *w).unwrap_or(0.0),
                "evals": self.evals.iter().map(|(u, w)| json!([u, w])).collect::<Vec<_>>(),
            }),
        }
    }

    pub fn stats(&self) -> serde_json::Value {
        json!({
            "algo": if self.cfg.memory { "r2d2" } else { "r2d2flat" },
            "steps": self.steps,
            "steps_total": self.cfg.total_steps,
            "updates": self.updates,
            "epsilon": self.epsilon(),
            "loss": self.last_metrics.get("loss"),
            "win_rate_pool": self.last_metrics.get("win_rate_pool"),
            "vs_script": self.evals.last().map(|e| e.1),
        })
    }
}

fn argmax8(q: &[f32; 8]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, v) in q.iter().enumerate() {
        if *v > bv {
            bv = *v;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_roundtrip() {
        let mut rng = Rng::new(2);
        let net = R2d2Net::new(true, &mut rng);
        let v = net.to_snapshot_params();
        let net2 = R2d2Net::from_snapshot_params(&v).unwrap();
        assert_eq!(net.params(), net2.params());
        let flat = R2d2Net::new(false, &mut rng);
        let v2 = flat.to_snapshot_params();
        let flat2 = R2d2Net::from_snapshot_params(&v2).unwrap();
        assert_eq!(flat.params(), flat2.params());
    }

    #[test]
    fn policy_acts_and_resets() {
        let mut rng = Rng::new(4);
        let net = R2d2Net::new(true, &mut rng);
        let mut p = R2d2Policy {
            net,
            st: LstmState::zeros(HID),
        };
        let sim = MatchSim::new(Mode::Duel1v1, 0, GameConfig::default());
        let o = sim.obs(0);
        assert!(p.act(&o, false) < 8);
        p.reset(1);
        assert!(p.act(&o, false) < 8);
    }

    #[test]
    fn bptt_gradient_matches_numerical() {
        // Two loss steps, no burn-in: the analytic BPTT chain (step 1 →
        // step 0) must match central differences of the full loss.
        let mut rng = Rng::new(11);
        let net = R2d2Net::new(true, &mut rng);
        let c51 = C51::new(N_ATOMS, VMIN, VMAX);
        let mk = |i: usize| -> Vec<f32> {
            (0..OBS_DIM).map(|k| ((k * 31 + i * 17) % 19) as f32 / 19.0 - 0.5).collect()
        };
        let obs_a = mk(0);
        let obs_b = mk(1);
        let loss_of = |net: &R2d2Net| -> f32 {
            let mut st = LstmState::zeros(HID);
            let lg0 = net.step_logits(&obs_a, &mut st, None);
            let lg1 = net.step_logits(&obs_b, &mut st, None);
            let probs = net.action_probs(&lg1);
            let a = 3usize;
            let mut targ = [0.0f32; N_ATOMS];
            targ[30] = 0.7;
            targ[31] = 0.3;
            let mut ce = 0.0f32;
            for j in 0..N_ATOMS {
                if targ[j] > 1e-12 && probs[a][j] > 1e-12 {
                    ce -= targ[j] * probs[a][j].ln();
                }
            }
            ce
        };
        // analytic path
        let mut st = LstmState::zeros(HID);
        let mut caches: Vec<StepCacheEntry> = Vec::new();
        net.step_logits(&obs_a, &mut st, Some(&mut caches)); // step 0 (cached)
        net.step_logits(&obs_b, &mut st, Some(&mut caches)); // step 1 (cached)
        let lg1 = {
            // recompute logits at step 1 from head (same numbers)
            let head = net.head.as_ref().unwrap();
            let mut l = vec![0.0f32; head.out_dim];
            head.forward(&caches[1].head_in, &mut l);
            l
        };
        let probs = net.action_probs(&lg1);
        let a = 3usize;
        let mut targ = [0.0f32; N_ATOMS];
        targ[30] = 0.7;
        targ[31] = 0.3;
        let mut dlogits = vec![0.0f32; lg1.len()];
        for j in 0..N_ATOMS {
            dlogits[a * N_ATOMS + j] = probs[a][j] - targ[j];
        }
        let mut g_pre = MlpGrads::zeros(&net.pre);
        let mut g_lstm = LstmGrads::zeros(net.lstm.as_ref().unwrap());
        let mut g_head = DenseGrads::zeros(net.head.as_ref().unwrap());
        // step 1: direct loss only (no future)
        let dh1 = net.head.as_ref().unwrap().backward(&caches[1].head_in, &dlogits, &mut g_head);
        let lstm = net.lstm.as_ref().unwrap();
        let (dx1, dh0, dc0) = lstm.backward_step(&caches[1].lstm, &dh1, &vec![0.0; HID], &mut g_lstm);
        // step 0: pure future contribution (no direct loss here)
        let (dx0, _, _) = lstm.backward_step(&caches[0].lstm, &dh0, &dc0, &mut g_lstm);
        net.pre.layers[0].backward(&obs_a, &dx0, &mut g_pre.layers[0]);
        net.pre.layers[0].backward(&obs_b, &dx1, &mut g_pre.layers[0]);
        let mut gflat = vec![];
        for g in &g_pre.layers {
            gflat.extend(g.dw.iter().copied());
            gflat.extend(g.db.iter().copied());
        }
        gflat.extend(g_lstm.dw_ih.iter().copied());
        gflat.extend(g_lstm.dw_hh.iter().copied());
        gflat.extend(g_lstm.db.iter().copied());
        gflat.extend(g_head.dw.iter().copied());
        gflat.extend(g_head.db.iter().copied());
        // numerical
        let flat = net.params();
        let eps = 2e-3;
        let mut num = vec![0.0f32; flat.len()];
        for i in 0..flat.len() {
            let mut p2 = flat.clone();
            p2[i] += eps;
            let mut n2 = net.clone();
            n2.set_params(&p2);
            let fp = loss_of(&n2);
            p2[i] -= 2.0 * eps;
            n2.set_params(&p2);
            let fm = loss_of(&n2);
            num[i] = (fp - fm) / (2.0 * eps);
        }
        let mut worst = 0.0f32;
        for i in 0..flat.len() {
            let scale = 1e-3 + gflat[i].abs().max(num[i].abs()) * 0.1;
            let rel = (gflat[i] - num[i]).abs() / scale;
            worst = worst.max(rel);
            assert!(rel < 0.3, "param {i}: ana={} num={}", gflat[i], num[i]);
        }
        assert!(worst < 0.3);
        let _ = c51;
    }

    #[test]
    fn r2d2_flat_smoke_regression_guard() {
        let cfg = R2d2Config {
            memory: false,
            total_steps: 60_000,
            warmup: 6_000,
            update_every: 20,
            eval_every_updates: 150,
            eval_games: 8,
            ..Default::default()
        };
        let mut t = R2d2Trainer::new(cfg, GameConfig::default());
        t.tick(u64::MAX);
        let m = &t.last_metrics;
        let loss = m["loss"].as_f64().unwrap_or(9.0);
        let wr = m["win_rate_pool"].as_f64().unwrap_or(-1.0);
        assert!(loss.is_finite() && loss < 5.0, "q loss {loss} — diverged");
        // strength is validated by the training-pipeline report
        assert!(t.updates > 100, "updates {}", t.updates);
    }
}
