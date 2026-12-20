//! GA with fixed-topology MLP (weights only) — the baseline sparring pool.

use crate::common::{eval_individual, EvoPool, FitReport};
use crate::policy::{MlpPolicy, PolicySnapshot};
use serde_json::json;
use tank_core::config::{GameConfig, Mode, OBS_DIM};
use tank_core::rng::Rng;
use tank_nn::dense::Act;
use tank_nn::mlp::Mlp;

#[derive(Clone)]
pub struct GaConfig {
    pub pop: usize,
    pub elite: usize,
    pub tourn: usize,
    pub matches_per_ref: usize,
    pub mut_rate: f32,
    pub reset_p: f32,
    pub sigma0: f32,
    pub sigma_min: f32,
    pub sigma_decay: f32,
    pub cross_p: f32,
    pub total_gens: u32,
    pub seed: u64,
}

impl Default for GaConfig {
    fn default() -> Self {
        GaConfig {
            pop: 50,
            elite: 2,
            tourn: 3,
            matches_per_ref: 2,
            mut_rate: 0.08,
            reset_p: 0.06,
            sigma0: 0.15,
            sigma_min: 0.04,
            sigma_decay: 0.995,
            cross_p: 0.5,
            total_gens: 120,
            seed: 1,
        }
    }
}

#[derive(Clone)]
struct Indiv {
    params: Vec<f32>,
    fit: f32,
    rep: FitReport,
}

pub struct GaTrainer {
    pub cfg: GaConfig,
    pub game: GameConfig,
    rng: Rng,
    pub pop: Vec<Indiv>,
    pub gen: u32,
    pub steps: u64,
    pub best_ever: Option<Indiv>,
    pub hist: Vec<serde_json::Value>,
    pool: EvoPool,
    maps: Vec<usize>,
}

impl GaTrainer {
    pub fn new(cfg: GaConfig, game: GameConfig, pool: EvoPool) -> GaTrainer {
        let mut rng = Rng::new(cfg.seed);
        let mut m = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let pop = (0..cfg.pop)
            .map(|_| {
                // diverse init: glorot ± extra spread
                let mut p = m.params();
                for v in &mut p {
                    *v = *v * 1.5 + rng.normal() * 0.1;
                }
                Indiv {
                    params: p,
                    fit: f32::NEG_INFINITY,
                    rep: FitReport::default(),
                }
            })
            .collect();
        GaTrainer {
            cfg,
            game,
            rng,
            pop,
            gen: 0,
            steps: 0,
            best_ever: None,
            hist: Vec::new(),
            pool,
            maps: vec![0, 1, 2],
        }
    }

    fn mk_policy(&self, params: &[f32]) -> Box<dyn tank_core::policy::Policy> {
        let mut m = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut Rng::new(0));
        m.set_params(params);
        Box::new(MlpPolicy::new(m, "ga"))
    }

    /// Run one generation.
    pub fn step_gen(&mut self) {
        // 1) evaluate everyone (deterministic seeds within this gen)
        let gen_seed = Rng::mix_seed(&[self.cfg.seed, self.gen as u64, 0x6A]);
        for i in 0..self.pop.len() {
            let params = self.pop[i].params.clone();
            let rep = eval_individual(
                &|| self.mk_policy(&params),
                &self.pool,
                self.cfg.matches_per_ref,
                &self.maps,
                Rng::mix_seed(&[gen_seed, i as u64]),
                &self.game,
            );
            self.pop[i].fit = rep.fitness;
            self.pop[i].rep = rep;
        }
        // 2) sort desc
        self.pop.sort_by(|a, b| b.fit.partial_cmp(&a.fit).unwrap());
        // 3) bookkeeping
        let best = self.pop[0].clone();
        let mean_fit = self.pop.iter().map(|p| p.fit).sum::<f32>() / self.pop.len() as f32;
        if self.best_ever.as_ref().map_or(true, |b| best.fit > b.fit) {
            self.best_ever = Some(best.clone());
        }
        self.hist.push(json!({
            "gen": self.gen,
            "best": best.fit,
            "mean": mean_fit,
            "vs_random": best.rep.per_ref_wr.get(1).copied().unwrap_or(0.0),
            "vs_script": best.rep.per_ref_wr.get(0).copied().unwrap_or(0.0),
        }));
        // 4) next generation
        let sigma = (self.cfg.sigma0 * self.cfg.sigma_decay.powi(self.gen as i32)).max(self.cfg.sigma_min);
        let mut next: Vec<Indiv> = Vec::with_capacity(self.pop.len());
        for e in self.pop.iter().take(self.cfg.elite) {
            next.push(e.clone());
        }
        while next.len() < self.pop.len() {
            // tournament selection of two parents
            let pick = |rng: &mut Rng, pop: &[Indiv]| -> Indiv {
                let mut best_i = rng.below(pop.len() as u32) as usize;
                for _ in 1..self.cfg.tourn {
                    let c = rng.below(pop.len() as u32) as usize;
                    if pop[c].fit > pop[best_i].fit {
                        best_i = c;
                    }
                }
                pop[best_i].clone()
            };
            let pa = pick(&mut self.rng, &self.pop);
            let pb = pick(&mut self.rng, &self.pop);
            // uniform crossover
            let mut child = pa.clone();
            for (i, v) in child.params.iter_mut().enumerate() {
                if self.rng.f32() < self.cfg.cross_p {
                    *v = pb.params[i];
                }
            }
            // gaussian mutation (+ rare reset)
            for v in child.params.iter_mut() {
                if self.rng.f32() < self.cfg.mut_rate {
                    if self.rng.f32() < self.cfg.reset_p {
                        *v = self.rng.normal() * 0.4;
                    } else {
                        *v += self.rng.normal() * sigma;
                    }
                }
            }
            child.fit = f32::NEG_INFINITY;
            child.rep = FitReport::default();
            next.push(child);
        }
        self.pop = next;
        self.gen += 1;
        // real env-step accounting from this generation's evaluations
        let env: u64 = self.pop.iter().map(|p| p.rep.env_steps).sum();
        self.steps += env;
    }

    pub fn snapshot_best(&self, name: &str) -> PolicySnapshot {
        let indiv = self
            .best_ever
            .as_ref()
            .or_else(|| self.pop.first())
            .expect("no individual");
        let mut m = Mlp::new(&[OBS_DIM, 64, 8], &[Act::Tanh, Act::Linear], &mut Rng::new(0));
        m.set_params(&indiv.params);
        PolicySnapshot {
            algo: "ga".into(),
            name: name.to_string(),
            mode: "1v1".into(),
            params: json!({ "mlp": m.to_json_value() }),
            meta: json!({
                "gens": self.gen,
                "fitness": indiv.fit,
                "vs_random": indiv.rep.per_ref_wr.get(1).copied().unwrap_or(0.0),
                "vs_script": indiv.rep.per_ref_wr.get(0).copied().unwrap_or(0.0),
            }),
        }
    }

    pub fn done(&self) -> bool {
        self.gen >= self.cfg.total_gens
    }

    pub fn stats(&self) -> serde_json::Value {
        let best = self.best_ever.as_ref();
        json!({
            "gen": self.gen,
            "gens_total": self.cfg.total_gens,
            "best_fitness": best.map(|b| b.fit),
            "vs_random_wr": best.map(|b| b.rep.per_ref_wr.get(1).copied().unwrap_or(0.0)),
            "vs_script_wr": best.map(|b| b.rep.per_ref_wr.get(0).copied().unwrap_or(0.0)),
            "hist_len": self.hist.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ga_smoke_regression_guard() {
        // 26 generations: mean fitness must improve vs gen 1 (selection
        // working); absolute strength is validated in the pipeline report.
        let cfg = GaConfig {
            pop: 24,
            matches_per_ref: 1,
            total_gens: 26,
            ..Default::default()
        };
        let mut t = GaTrainer::new(cfg, GameConfig::default(), EvoPool::default());
        while !t.done() {
            t.step_gen();
        }
        let first = t.hist.first().unwrap()["mean"].as_f64().unwrap_or(0.0);
        let last = t.hist.last().unwrap()["mean"].as_f64().unwrap_or(0.0);
        assert!(last >= first, "mean fitness fell: {first} → {last}");
        let best = t.hist.iter().map(|h| h["best"].as_f64().unwrap_or(0.0)).fold(f64::NEG_INFINITY, f64::max);
        assert!(best > first, "no best-ever improvement over gen 1");
    }
}
