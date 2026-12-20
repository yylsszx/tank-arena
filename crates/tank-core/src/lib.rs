//! tank-core: the shared tank-arena infrastructure.
//!
//! 2D top-down arena, fixed obstacle maps, 1v1 & 2v2 modes, raycast
//! perception (OBS_DIM = 93), 8 discrete actions, shared reward baseline,
//! match runner, round-robin league and 10-dim behavior fingerprints.
//! Everything is deterministic given seeds and action sequences.

pub mod arena;
pub mod config;
pub mod geom;
pub mod league;
pub mod obs;
pub mod policy;
pub mod rng;
pub mod sim;
pub mod stats;

pub use config::{FP_DIM, GameConfig, Mode, OBS_DIM, ACTIONS};
pub use league::{play_match, LeagueResult, LeagueTeam, MatchResult};
pub use policy::{act_from_logits, softmax8, IdlePolicy, Policy, RandomPolicy};
pub use sim::{Event, MatchSim, Projectile, TankState};

#[cfg(test)]
mod tests {
    #[test]
    fn maps_validate() {
        super::arena::validate_maps(&super::config::GameConfig::default()).expect("maps");
    }
}
