//! Policy snapshots (serde JSON), the loader, and the MLP runtime policy.

use crate::rules::ScriptPolicy;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tank_core::policy::{act_from_logits, Policy, RandomPolicy};
use tank_core::rng::Rng;
use tank_nn::mlp::Mlp;

/// A serializable policy checkpoint. `params` is algorithm-specific JSON.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PolicySnapshot {
    pub algo: String,
    pub name: String,
    pub mode: String,
    pub params: serde_json::Value,
    #[serde(default)]
    pub meta: serde_json::Value,
}

impl PolicySnapshot {
    pub fn random() -> PolicySnapshot {
        PolicySnapshot {
            algo: "random".into(),
            name: "随机策略".into(),
            mode: "1v1/2v2".into(),
            params: serde_json::json!({}),
            meta: serde_json::json!({}),
        }
    }
    pub fn script() -> PolicySnapshot {
        PolicySnapshot {
            algo: "script".into(),
            name: "规则脚本".into(),
            mode: "1v1/2v2".into(),
            params: serde_json::json!({}),
            meta: serde_json::json!({}),
        }
    }
}

/// Runtime policy backed by a plain MLP (GA / CMA-ES / PPO / SDSAC / MAPPO
/// all act through this at deployment — the differences live in the weights).
pub struct MlpPolicy {
    pub mlp: Mlp,
    pub temperature: f32,
    rng: Rng,
    tag: &'static str,
}

impl MlpPolicy {
    pub fn new(mlp: Mlp, tag: &'static str) -> MlpPolicy {
        MlpPolicy {
            mlp,
            temperature: 1.0,
            rng: Rng::new(0),
            tag,
        }
    }
    pub fn from_json(v: &serde_json::Value, tag: &'static str) -> Option<MlpPolicy> {
        Mlp::from_json_value(v.get("mlp")?).map(|m| MlpPolicy::new(m, tag))
    }
}

impl Policy for MlpPolicy {
    fn act(&mut self, obs: &[f32], stochastic: bool) -> u8 {
        let mut buf = Vec::new();
        let out = self.mlp.forward_tmp(obs, &mut buf);
        let mut l8 = [0.0f32; 8];
        l8.copy_from_slice(&out);
        act_from_logits(&l8, stochastic, self.temperature, &mut self.rng)
    }
    fn reset(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
    }
    fn kind(&self) -> &'static str {
        self.tag
    }
}

/// Build a runtime policy from a snapshot.
pub fn load_policy(snap: &PolicySnapshot) -> Result<Box<dyn Policy>, String> {
    match snap.algo.as_str() {
        "random" => Ok(Box::new(RandomPolicy::new())),
        "script" => Ok(Box::new(ScriptPolicy::new())),
        "mlp" | "ga" | "cmaes" => MlpPolicy::from_json(&snap.params, "mlp")
            .map(|p| Box::new(p) as Box<dyn Policy>)
            .ok_or_else(|| "bad mlp params".into()),
        "ppo" => MlpPolicy::from_json(&snap.params, "ppo")
            .map(|p| Box::new(p) as Box<dyn Policy>)
            .ok_or_else(|| "bad ppo params".into()),
        "sdsac" => MlpPolicy::from_json(&snap.params, "sdsac")
            .map(|p| Box::new(p) as Box<dyn Policy>)
            .ok_or_else(|| "bad sdsac params".into()),
        "mappo" => MlpPolicy::from_json(&snap.params, "mappo")
            .map(|p| Box::new(p) as Box<dyn Policy>)
            .ok_or_else(|| "bad mappo params".into()),
        "r2d2" | "r2d2flat" => crate::r2d2::R2d2Policy::from_snapshot(snap)
            .map(|p| Box::new(p) as Box<dyn Policy>)
            .ok_or_else(|| "bad r2d2 params".into()),
        "neat" => crate::neat::NeatPolicy::from_snapshot(snap)
            .map(|p| Box::new(p) as Box<dyn Policy>)
            .ok_or_else(|| "bad neat params".into()),
        "maddpg" => Err("maddpg needs load_policy_slot (two actors)".into()),
        other => Err(format!("unknown algo {other}")),
    }
}

/// Slot-aware loader for team policies. In 2v2:
///  - maddpg: slot 0/1 = the two distinct actors;
///  - everything else: both slots share the same weights (independent
///    instances, each with its own RNG/recurrent state).
pub fn load_policy_slot(snap: &PolicySnapshot, slot: usize) -> Result<Box<dyn Policy>, String> {
    if snap.algo == "maddpg" {
        let actors = snap
            .params
            .get("actors")
            .and_then(|a| a.as_array())
            .ok_or("maddpg snapshot without actors")?;
        let one = actors.get(slot).or_else(|| actors.first()).ok_or("empty actors")?;
        let v = serde_json::json!({ "mlp": one });
        return MlpPolicy::from_json(&v, "maddpg")
            .map(|p| Box::new(p) as Box<dyn Policy>)
            .ok_or_else(|| "bad maddpg actor".into());
    }
    load_policy(snap)
}

/// Build a team factory list for leagues / evaluation / the web app.
pub fn team_factories(snap: &PolicySnapshot, tanks_per_team: usize) -> Vec<Arc<dyn Fn() -> Box<dyn Policy> + Send + Sync>> {
    let snap = Arc::new(snap.clone());
    (0..tanks_per_team)
        .map(move |slot| {
            let s = snap.clone();
            let f: Arc<dyn Fn() -> Box<dyn Policy> + Send + Sync> = Arc::new(move || {
                load_policy_slot(&s, slot).unwrap_or_else(|_| Box::new(RandomPolicy::new()))
            });
            f
        })
        .collect()
}

/// Convenience LeagueTeam construction.
pub fn league_team(name: &str, snap: &PolicySnapshot, tanks_per_team: usize) -> tank_core::league::LeagueTeam {
    tank_core::league::LeagueTeam {
        name: name.to_string(),
        make: team_factories(snap, tanks_per_team)
            .into_iter()
            .map(|f| {
                let f = f;
                let g: Box<dyn Fn() -> Box<dyn Policy> + Send> = Box::new(move || f());
                g
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlp_snapshot_roundtrip() {
        let mut rng = Rng::new(9);
        let mlp = Mlp::new(&[93, 64, 8], &[tank_nn::dense::Act::Tanh, tank_nn::dense::Act::Linear], &mut rng);
        let snap = PolicySnapshot {
            algo: "ga".into(),
            name: "test".into(),
            mode: "1v1".into(),
            params: serde_json::json!({ "mlp": mlp.to_json_value() }),
            meta: serde_json::json!({"x": 1}),
        };
        let json = serde_json::to_string(&snap).unwrap();
        let back: PolicySnapshot = serde_json::from_str(&json).unwrap();
        let mut p = load_policy(&back).unwrap();
        let sim = tank_core::MatchSim::new(tank_core::Mode::Duel1v1, 0, Default::default());
        let o = sim.obs(0);
        let a = p.act(&o, false);
        assert!(a < 8);
    }
}
