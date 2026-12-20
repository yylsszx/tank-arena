//! NEAT genomes: node/connection genes, mutations, compatibility, crossover.

use std::collections::HashMap;
use tank_core::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Input,
    Hidden,
    Output,
}

#[derive(Clone, Debug)]
pub struct NodeGene {
    pub id: usize,
    pub kind: NodeKind,
}

#[derive(Clone, Debug)]
pub struct ConnGene {
    pub in_id: usize,
    pub out_id: usize,
    pub w: f32,
    pub enabled: bool,
    pub innov: usize,
}

#[derive(Clone, Debug)]
pub struct Genome {
    pub nodes: Vec<NodeGene>, // sorted by id
    pub conns: Vec<ConnGene>, // sorted by innov
    pub fitness: f32,
    pub species: usize,
}

/// Global innovation bookkeeping shared by the population.
pub struct InnovRegistry {
    map: HashMap<(usize, usize), usize>,
    next_innov: usize,
    pub next_node: usize,
}

impl InnovRegistry {
    pub fn new(n_in: usize, n_out: usize) -> InnovRegistry {
        InnovRegistry {
            map: HashMap::new(),
            next_innov: 0,
            next_node: n_in + n_out,
        }
    }
    pub fn innov_of(&mut self, i: usize, o: usize) -> usize {
        if let Some(&v) = self.map.get(&(i, o)) {
            return v;
        }
        let v = self.next_innov;
        self.next_innov += 1;
        self.map.insert((i, o), v);
        v
    }
}

impl Genome {
    /// Minimal genome: every output connected to `per_out` random inputs.
    pub fn initial(n_in: usize, n_out: usize, per_out: usize, rng: &mut Rng) -> Genome {
        let mut nodes = Vec::with_capacity(n_in + n_out);
        for i in 0..n_in {
            nodes.push(NodeGene { id: i, kind: NodeKind::Input });
        }
        for o in 0..n_out {
            nodes.push(NodeGene { id: n_in + o, kind: NodeKind::Output });
        }
        let mut conns = Vec::new();
        let mut innov = 0usize;
        for o in 0..n_out {
            let mut chosen: Vec<usize> = Vec::new();
            while chosen.len() < per_out.min(n_in) {
                let c = rng.below(n_in as u32) as usize;
                if !chosen.contains(&c) {
                    chosen.push(c);
                }
            }
            for c in chosen {
                conns.push(ConnGene {
                    in_id: c,
                    out_id: n_in + o,
                    w: rng.normal() * 0.8,
                    enabled: true,
                    innov,
                });
                innov += 1;
            }
        }
        Genome {
            nodes,
            conns,
            fitness: 0.0,
            species: 0,
        }
    }

    pub fn n_in(&self) -> usize {
        self.nodes.iter().filter(|n| n.kind == NodeKind::Input).count()
    }
    pub fn n_out(&self) -> usize {
        self.nodes.iter().filter(|n| n.kind == NodeKind::Output).count()
    }

    pub fn mutate_weights(&mut self, rng: &mut Rng) {
        for c in &mut self.conns {
            if !c.enabled {
                continue;
            }
            if rng.f32() < 0.9 {
                c.w += rng.normal() * 0.25;
            } else {
                c.w = rng.normal() * 1.0;
            }
            c.w = c.w.clamp(-4.0, 4.0);
        }
    }

    /// Does `src` reach `dst` through enabled conns? (used for cycle check)
    fn reaches(&self, src: usize, dst: usize) -> bool {
        if src == dst {
            return true;
        }
        // BFS over outgoing enabled conns
        let mut stack = vec![src];
        let mut seen = vec![false; self.next_node_id_upper()];
        seen[src] = true;
        while let Some(x) = stack.pop() {
            for c in &self.conns {
                if c.enabled && c.in_id == x {
                    if c.out_id == dst {
                        return true;
                    }
                    if !seen[c.out_id] {
                        seen[c.out_id] = true;
                        stack.push(c.out_id);
                    }
                }
            }
        }
        false
    }

    fn next_node_id_upper(&self) -> usize {
        self.nodes.iter().map(|n| n.id + 1).max().unwrap_or(1)
    }

    pub fn add_conn(&mut self, rng: &mut Rng, reg: &mut InnovRegistry) {
        let n_in = self.nodes.iter().filter(|n| n.kind == NodeKind::Input).count();
        let _ = n_in;
        let candidates_in: Vec<usize> = self
            .nodes
            .iter()
            .filter(|n| n.kind != NodeKind::Output)
            .map(|n| n.id)
            .collect();
        let candidates_out: Vec<usize> = self
            .nodes
            .iter()
            .filter(|n| n.kind != NodeKind::Input)
            .map(|n| n.id)
            .collect();
        if candidates_in.is_empty() || candidates_out.is_empty() {
            return;
        }
        for _try in 0..8 {
            let i = *rng.pick(&candidates_in);
            let o = *rng.pick(&candidates_out);
            if i == o {
                continue;
            }
            // feedforward only: reject if o already reaches i (would close a cycle)
            if self.reaches(o, i) {
                continue;
            }
            if let Some(existing) = self.conns.iter_mut().find(|c| c.in_id == i && c.out_id == o) {
                if existing.enabled {
                    return;
                }
                if rng.f32() < 0.5 {
                    existing.enabled = true;
                    existing.w = rng.normal() * 0.8;
                }
                return;
            }
            let innov = reg.innov_of(i, o);
            self.conns.push(ConnGene {
                in_id: i,
                out_id: o,
                w: rng.normal() * 0.8,
                enabled: true,
                innov,
            });
            self.conns.sort_by_key(|c| c.innov);
            return;
        }
    }

    pub fn add_node(&mut self, rng: &mut Rng, reg: &mut InnovRegistry) {
        let enabled: Vec<usize> = self
            .conns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.enabled)
            .map(|(i, _)| i)
            .collect();
        if enabled.is_empty() {
            return;
        }
        let ci = *rng.pick(&enabled);
        let old = self.conns[ci].clone();
        self.conns[ci].enabled = false;
        let new_id = reg.next_node;
        reg.next_node += 1;
        let innov1 = reg.innov_of(old.in_id, new_id);
        let innov2 = reg.innov_of(new_id, old.out_id);
        self.conns.push(ConnGene {
            in_id: old.in_id,
            out_id: new_id,
            w: 1.0,
            enabled: true,
            innov: innov1,
        });
        self.conns.push(ConnGene {
            in_id: new_id,
            out_id: old.out_id,
            w: old.w,
            enabled: true,
            innov: innov2,
        });
        let pos = self.nodes.partition_point(|n| n.id < new_id);
        self.nodes.insert(pos, NodeGene { id: new_id, kind: NodeKind::Hidden });
        self.conns.sort_by_key(|c| c.innov);
    }

    /// NEAT compatibility distance.
    pub fn compat(&self, other: &Genome, c1: f32, c2: f32, c3: f32) -> f32 {
        let (a, b) = if self.conns.len() <= other.conns.len() {
            (&self.conns, &other.conns)
        } else {
            (&other.conns, &self.conns)
        };
        let mut ai = 0usize;
        let mut bi = 0usize;
        let mut matching = 0usize;
        let mut wdiff = 0.0f32;
        let mut excess = 0usize;
        let mut disjoint = 0usize;
        let mut last_innov_a = 0usize;
        while ai < a.len() && bi < b.len() {
            let ia = a[ai].innov;
            let ib = b[bi].innov;
            if ia == ib {
                wdiff += (a[ai].w - b[bi].w).abs();
                matching += 1;
                ai += 1;
                bi += 1;
                last_innov_a = ia;
            } else if ia < ib {
                disjoint += 1;
                ai += 1;
            } else {
                disjoint += 1;
                bi += 1;
            }
        }
        if ai < a.len() {
            excess = a.len() - ai;
        }
        let _ = last_innov_a;
        let n = a.len().max(1) as f32;
        (c1 * excess as f32 + c2 * disjoint as f32) / n + c3 * (wdiff / matching.max(1) as f32)
    }

    /// Sexual crossover; `fitter` should have ≥ fitness.
    pub fn crossover(fitter: &Genome, weaker: &Genome, rng: &mut Rng) -> Genome {
        let mut conns = Vec::with_capacity(fitter.conns.len());
        for c in &fitter.conns {
            match weaker.conns.iter().find(|w| w.innov == c.innov) {
                Some(w) => {
                    let wv = if rng.f32() < 0.75 { c.w } else { w.w };
                    // 75% chance a gene disabled in either parent stays disabled
                    let disabled = (c.enabled == false) || (w.enabled == false);
                    let enabled = if disabled {
                        rng.f32() < 0.25
                    } else {
                        true
                    };
                    conns.push(ConnGene {
                        in_id: c.in_id,
                        out_id: c.out_id,
                        w: wv,
                        enabled,
                        innov: c.innov,
                    });
                }
                None => {
                    conns.push(c.clone());
                }
            }
        }
        // nodes: union (children inherit the fitter parent's node set superset)
        let mut nodes = fitter.nodes.clone();
        for n in &weaker.nodes {
            if !nodes.iter().any(|x| x.id == n.id) {
                nodes.push(n.clone());
            }
        }
        nodes.sort_by_key(|n| n.id);
        Genome {
            nodes,
            conns,
            fitness: 0.0,
            species: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_genome_sane() {
        let mut rng = Rng::new(1);
        let g = Genome::initial(93, 8, 10, &mut rng);
        assert_eq!(g.n_in(), 93);
        assert_eq!(g.n_out(), 8);
        assert_eq!(g.conns.len(), 80);
    }

    #[test]
    fn add_node_splits_conn() {
        let mut rng = Rng::new(2);
        let mut g = Genome::initial(93, 8, 4, &mut rng);
        let mut reg = InnovRegistry::new(93, 8);
        let before = g.conns.len();
        let before_nodes = g.nodes.len();
        g.add_node(&mut rng, &mut reg);
        assert_eq!(g.nodes.len(), before_nodes + 1);
        assert_eq!(g.conns.len(), before + 2);
        // exactly one conn got disabled
        assert_eq!(g.conns.iter().filter(|c| !c.enabled).count(), 1);
        // new node is hidden and has both in/out conns
        let hid = g.nodes.iter().find(|n| n.kind == NodeKind::Hidden).unwrap();
        assert!(g.conns.iter().any(|c| c.out_id == hid.id && c.w == 1.0));
        assert!(g.conns.iter().any(|c| c.in_id == hid.id));
    }

    #[test]
    fn compat_identical_is_zero() {
        let mut rng = Rng::new(3);
        let g = Genome::initial(93, 8, 6, &mut rng);
        let d = g.compat(&g, 1.2, 1.0, 1.5);
        assert!(d < 1e-4, "{d}");
    }

    #[test]
    fn crossover_keeps_fitter_structure() {
        let mut rng = Rng::new(4);
        let mut a = Genome::initial(93, 8, 6, &mut rng);
        let mut b = Genome::initial(93, 8, 6, &mut rng);
        a.fitness = 10.0;
        let child = Genome::crossover(&a, &b, &mut rng);
        assert!(child.conns.len() >= a.conns.len());
    }
}
