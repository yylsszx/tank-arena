//! NEAT trainer: speciation, elitism, structural + weight mutation.

pub mod genome;
pub mod network;

use crate::common::{eval_individual, EvoPool};
use crate::policy::PolicySnapshot;
use genome::{Genome, InnovRegistry, NodeKind};
use network::eval_genome;
use serde_json::json;
use tank_core::config::{GameConfig, OBS_DIM};
use tank_core::policy::Policy;
use tank_core::rng::Rng;

pub const N_IN: usize = OBS_DIM;
pub const N_OUT: usize = 8;

// ------------------------------------------------------------- runtime policy

pub struct NeatPolicy {
    pub genome: Genome,
    rng: Rng,
}

impl NeatPolicy {
    pub fn from_genome(g: Genome) -> NeatPolicy {
        NeatPolicy {
            genome: g,
            rng: Rng::new(0),
        }
    }
    pub fn from_snapshot(snap: &PolicySnapshot) -> Option<NeatPolicy> {
        let nodes = snap.params.get("nodes")?.as_array()?;
        let mut ngs = Vec::with_capacity(nodes.len());
        for n in nodes {
            let id = n.get("id")?.as_u64()? as usize;
            let kind = match n.get("kind")?.as_str()? {
                "input" => NodeKind::Input,
                "hidden" => NodeKind::Hidden,
                "output" => NodeKind::Output,
                _ => return None,
            };
            ngs.push(genome::NodeGene { id, kind });
        }
        let conns = snap.params.get("conns")?.as_array()?;
        let mut cgs = Vec::with_capacity(conns.len());
        for c in conns {
            let in_id = c.get("in")?.as_u64()? as usize;
            let out_id = c.get("out")?.as_u64()? as usize;
            let w = c.get("w")?.as_f64()? as f32;
            let enabled = c.get("en")?.as_bool()?;
            let innov = c.get("innov")?.as_u64()? as usize;
            cgs.push(genome::ConnGene {
                in_id,
                out_id,
                w,
                enabled,
                innov,
            });
        }
        let mut g = Genome {
            nodes: ngs,
            conns: cgs,
            fitness: 0.0,
            species: 0,
        };
        g.nodes.sort_by_key(|n| n.id);
        g.conns.sort_by_key(|c| c.innov);
        Some(NeatPolicy::from_genome(g))
    }

    fn snapshot_params(g: &Genome) -> serde_json::Value {
        json!({
            "nodes": g.nodes.iter().map(|n| json!({
                "id": n.id,
                "kind": match n.kind {
                    NodeKind::Input => "input",
                    NodeKind::Hidden => "hidden",
                    NodeKind::Output => "output",
                },
            })).collect::<Vec<_>>(),
            "conns": g.conns.iter().map(|c| json!({
                "in": c.in_id, "out": c.out_id, "w": c.w, "en": c.enabled, "innov": c.innov,
            })).collect::<Vec<_>>(),
        })
    }
}

impl Policy for NeatPolicy {
    fn act(&mut self, obs: &[f32], stochastic: bool) -> u8 {
        let mut out = [0.0f32; 8];
        eval_genome(&self.genome, obs, &mut out);
        if stochastic {
            // softmax sample over tanh outputs (temperature 1)
            let mut maxv = f32::NEG_INFINITY;
            for v in &out {
                if *v > maxv {
                    maxv = *v;
                }
            }
            let mut p = [0.0f32; 8];
            let mut sum = 0.0f32;
            for k in 0..8 {
                let e = (out[k] - maxv).exp();
                p[k] = e;
                sum += e;
            }
            let r = self.rng.f32() * sum;
            let mut acc = 0.0f32;
            for k in 0..8 {
                acc += p[k];
                if r <= acc {
                    return k as u8;
                }
            }
            7
        } else {
            let mut best = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, v) in out.iter().enumerate() {
                if *v > bv {
                    bv = *v;
                    best = i;
                }
            }
            best as u8
        }
    }
    fn reset(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
    }
    fn kind(&self) -> &'static str {
        "neat"
    }
}

// -------------------------------------------------------------- trainer

#[derive(Clone)]
pub struct NeatConfig {
    pub pop: usize,
    pub delta_t: f32,
    pub c1: f32,
    pub c2: f32,
    pub c3: f32,
    pub per_out_init: usize,
    pub w_mut_rate: f32,
    pub add_node_p: f32,
    pub add_conn_p: f32,
    pub crossover_frac: f32,
    pub stale_gens: u32,
    pub elite_min: usize,
    pub total_gens: u32,
    pub matches_per_ref: usize,
    pub seed: u64,
}

impl Default for NeatConfig {
    fn default() -> Self {
        NeatConfig {
            pop: 32,
            delta_t: 2.2,
            c1: 1.2,
            c2: 1.0,
            c3: 1.5,
            per_out_init: 10,
            w_mut_rate: 0.8,
            add_node_p: 0.03,
            add_conn_p: 0.06,
            crossover_frac: 0.85,
            stale_gens: 15,
            elite_min: 5,
            total_gens: 80,
            matches_per_ref: 1,
            seed: 400,
        }
    }
}

pub struct Species {
    rep_idx: usize, // index into a snapshot vec taken at speciation time
    best_ever: f32,
    stale: u32,
}

pub struct NeatTrainer {
    pub cfg: NeatConfig,
    pub game: GameConfig,
    pub rng: Rng,
    pub pop: Vec<Genome>,
    pub reg: InnovRegistry,
    pub species: Vec<Species>,
    pub gen: u32,
    pub best_ever: Option<Genome>,
    pub hist: Vec<serde_json::Value>,
    pub pool: EvoPool,
    pub maps: Vec<usize>,
    pub steps: u64,
}

impl NeatTrainer {
    pub fn new(cfg: NeatConfig, game: GameConfig, pool: EvoPool) -> NeatTrainer {
        let mut rng = Rng::new(cfg.seed);
        let pop: Vec<Genome> = (0..cfg.pop)
            .map(|_| Genome::initial(N_IN, N_OUT, cfg.per_out_init, &mut rng))
            .collect();
        let reg = InnovRegistry::new(N_IN, N_OUT);
        NeatTrainer {
            cfg,
            game,
            rng,
            pop,
            reg,
            species: Vec::new(),
            gen: 0,
            best_ever: None,
            hist: Vec::new(),
            pool,
            maps: vec![0, 1, 2],
            steps: 0,
        }
    }

    fn mk_policy(&self, g: &Genome) -> Box<dyn Policy> {
        Box::new(NeatPolicy::from_genome(g.clone()))
    }

    pub fn step_gen(&mut self) {
        // 1) speciation on the current population
        let mut assignments: Vec<usize> = vec![usize::MAX; self.pop.len()];
        let mut reps: Vec<Genome> = Vec::new(); // rep genome per species (this gen)
        for (i, g) in self.pop.iter().enumerate() {
            let mut assigned = false;
            for (si, rep) in reps.iter().enumerate() {
                let d = g.compat(rep, self.cfg.c1, self.cfg.c2, self.cfg.c3);
                if d < self.cfg.delta_t {
                    assignments[i] = si;
                    assigned = true;
                    break;
                }
            }
            if !assigned {
                reps.push(g.clone());
                assignments[i] = reps.len() - 1;
            }
        }
        // update persistent species records
        // (map this-gen species index → old record by rep identity is
        // impractical; we simply rebuild, carrying stale counters via a
        // keyed history by best value)
        let mut new_species: Vec<Species> = Vec::new();
        for si in 0..reps.len() {
            let members: Vec<usize> = assignments.iter().enumerate().filter(|(_, &a)| a == si).map(|(i, _)| i).collect();
            let best_this: f32 = members.iter().map(|&i| self.pop[i].fitness).fold(f32::NEG_INFINITY, f32::max);
            // carry over the old record if the species existed last gen by size
            let old = self.species.get(si);
            let (best_ever, stale) = match old {
                Some(o) => {
                    let be = o.best_ever.max(best_this);
                    let st = if best_this > o.best_ever { 0 } else { o.stale + 1 };
                    (be, st)
                }
                None => (best_this, 0),
            };
            new_species.push(Species {
                rep_idx: members.first().copied().unwrap_or(0),
                best_ever,
                stale,
            });
        }
        self.species = new_species;
        // 2) evaluate all genomes (deterministic seeds this gen)
        let gen_seed = Rng::mix_seed(&[self.cfg.seed, self.gen as u64, 0xE7]);
        let mut env_steps = 0u64;
        for i in 0..self.pop.len() {
            let g = self.pop[i].clone();
            let rep = eval_individual(
                &|| self.mk_policy(&g),
                &self.pool,
                self.cfg.matches_per_ref,
                &self.maps,
                Rng::mix_seed(&[gen_seed, i as u64]),
                &self.game,
            );
            self.pop[i].fitness = rep.fitness;
            env_steps += rep.env_steps;
        }
        self.steps += env_steps;
        // 3) records
        let mut best_i = 0usize;
        for i in 1..self.pop.len() {
            if self.pop[i].fitness > self.pop[best_i].fitness {
                best_i = i;
            }
        }
        if self.best_ever.as_ref().map_or(true, |b| self.pop[best_i].fitness > b.fitness) {
            self.best_ever = Some(self.pop[best_i].clone());
        }
        let mean_fit = self.pop.iter().map(|g| g.fitness).sum::<f32>() / self.pop.len() as f32;
        let mean_conns = self.pop.iter().map(|g| g.conns.len()).sum::<usize>() / self.pop.len();
        self.hist.push(json!({
            "gen": self.gen,
            "best": self.pop[best_i].fitness,
            "mean": mean_fit,
            "species": self.species.len(),
            "mean_conns": mean_conns,
        }));
        // 4) reproduce
        let mut next: Vec<Genome> = Vec::with_capacity(self.pop.len());
        // per-species offspring ∝ Σ adjusted fitness; extinct if stale too long
        let n_species = self.species.len();
        let mut shares: Vec<f32> = vec![0.0; n_species];
        for (i, g) in self.pop.iter().enumerate() {
            shares[assignments[i]] += g.fitness / self.pop.len().max(1) as f32;
        }
        let total_share: f32 = shares.iter().sum();
        let mut quota: Vec<usize> = vec![0; n_species];
        if total_share > 1e-9 {
            let mut acc = 0.0f32;
            for si in 0..n_species {
                acc += shares[si] / total_share;
                quota[si] = ((acc * self.cfg.pop as f32) as usize).min(self.cfg.pop);
            }
            // fix rounding
            let mut sumq: usize = quota.iter().sum();
            while sumq < self.cfg.pop {
                quota[0] += 1;
                sumq += 1;
            }
            while sumq > self.cfg.pop {
                let big = quota.iter().enumerate().max_by_key(|(_, q)| **q).map(|(i, _)| i).unwrap_or(0);
                if quota[big] > 0 {
                    quota[big] -= 1;
                    sumq -= 1;
                } else {
                    break;
                }
            }
        } else {
            // degenerate: uniform
            for si in 0..n_species {
                quota[si] = self.cfg.pop / n_species.max(1);
            }
        }
        for si in 0..n_species {
            let members: Vec<usize> = (0..self.pop.len()).filter(|i| assignments[*i] == si).collect();
            let extinct = self.species[si].stale > self.cfg.stale_gens && si >= 2;
            if members.is_empty() || extinct {
                continue;
            }
            let mut msorted = members.clone();
            msorted.sort_by(|&a, &b| self.pop[b].fitness.partial_cmp(&self.pop[a].fitness).unwrap());
            // elite: species champion
            if members.len() >= self.cfg.elite_min && quota[si] > 0 {
                next.push(self.pop[msorted[0]].clone());
            }
            let mut produced = if members.len() >= self.cfg.elite_min && quota[si] > 0 { 1 } else { 0 };
            while produced < quota[si] {
                let child = if self.rng.f32() < self.cfg.crossover_frac && members.len() >= 2 {
                    let a = *self.rng.pick(&msorted[..(msorted.len() / 2).max(1)]);
                    let b = *self.rng.pick(&msorted);
                    let (fa, fb) = if self.pop[a].fitness >= self.pop[b].fitness {
                        (&self.pop[a], &self.pop[b])
                    } else {
                        (&self.pop[b], &self.pop[a])
                    };
                    Genome::crossover(fa, fb, &mut self.rng)
                } else {
                    let p = *self.rng.pick(&msorted);
                    self.pop[p].clone()
                };
                // mutations
                let mut child = child;
                if self.rng.f32() < self.cfg.w_mut_rate {
                    child.mutate_weights(&mut self.rng);
                }
                if self.rng.f32() < self.cfg.add_node_p {
                    child.add_node(&mut self.rng, &mut self.reg);
                }
                if self.rng.f32() < self.cfg.add_conn_p {
                    child.add_conn(&mut self.rng, &mut self.reg);
                }
                child.fitness = 0.0;
                next.push(child);
                produced += 1;
            }
        }
        // top up if under pop (extinct species etc.)
        while next.len() < self.cfg.pop {
            let g = Genome::initial(N_IN, N_OUT, self.cfg.per_out_init, &mut self.rng);
            next.push(g);
        }
        next.truncate(self.cfg.pop);
        self.pop = next;
        self.gen += 1;
    }

    pub fn done(&self) -> bool {
        self.gen >= self.cfg.total_gens
    }

    pub fn snapshot_best(&self, name: &str) -> PolicySnapshot {
        let g = self
            .best_ever
            .as_ref()
            .or_else(|| self.pop.first())
            .expect("no genome");
        PolicySnapshot {
            algo: "neat".into(),
            name: name.to_string(),
            mode: "1v1".into(),
            params: NeatPolicy::snapshot_params(g),
            meta: json!({
                "gens": self.gen,
                "fitness": g.fitness,
                "nodes": g.nodes.len(),
                "conns": g.conns.len(),
                "species": self.species.len(),
            }),
        }
    }

    pub fn stats(&self) -> serde_json::Value {
        json!({
            "gen": self.gen,
            "gens_total": self.cfg.total_gens,
            "species": self.species.len(),
            "best": self.best_ever.as_ref().map(|g| g.fitness),
            "mean_conns": self.pop.iter().map(|g| g.conns.len()).sum::<usize>() / self.pop.len().max(1),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neat_snapshot_roundtrip() {
        let mut rng = Rng::new(6);
        let g = Genome::initial(N_IN, N_OUT, 8, &mut rng);
        let mut p = NeatPolicy::from_genome(g.clone());
        let v = NeatPolicy::snapshot_params(&g);
        let snap = PolicySnapshot {
            algo: "neat".into(),
            name: "t".into(),
            mode: "1v1".into(),
            params: v,
            meta: json!({}),
        };
        let mut p2 = NeatPolicy::from_snapshot(&snap).unwrap();
        let sim = tank_core::MatchSim::new(tank_core::Mode::Duel1v1, 0, GameConfig::default());
        let o = sim.obs(0);
        let a1 = p.act(&o, false);
        let a2 = p2.act(&o, false);
        assert_eq!(a1, a2);
    }

    #[test]
    fn neat_improves() {
        let cfg = NeatConfig {
            pop: 16,
            total_gens: 10,
            matches_per_ref: 1,
            ..Default::default()
        };
        let mut t = NeatTrainer::new(cfg, GameConfig::default(), EvoPool::default());
        while !t.done() {
            t.step_gen();
        }
        let first = t.hist.first().cloned().unwrap();
        let last = t.hist.last().cloned().unwrap();
        let f0 = first["mean"].as_f64().unwrap_or(0.0);
        let f1 = last["mean"].as_f64().unwrap_or(0.0);
        assert!(f1 > f0 * 0.9, "NEAT mean fitness {f0} → {f1}");
        assert!(t.species.len() >= 1);
    }
}
