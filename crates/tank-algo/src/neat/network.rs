//! NEAT phenotype: feedforward evaluation of a genome (topological order).

use super::genome::{Genome, NodeKind};
use tank_core::config::OBS_DIM;

/// Evaluate `g` on an observation; writes 8 action values into `out`.
/// Hidden and output nodes use tanh; inputs pass through.
pub fn eval_genome(g: &Genome, obs: &[f32], out: &mut [f32; 8]) {
    debug_assert!(obs.len() >= OBS_DIM);
    let n_upper = g.nodes.iter().map(|n| n.id + 1).max().unwrap_or(1);
    let mut value = vec![0.0f32; n_upper];
    let mut ready = vec![false; n_upper];
    // inputs
    for n in &g.nodes {
        if n.kind == NodeKind::Input {
            if n.id < obs.len() {
                value[n.id] = obs[n.id];
                ready[n.id] = true;
            }
        }
    }
    // topological evaluation: iterate until no change (feedforward guaranteed
    // by cycle-rejecting mutations, so this converges in ≤ passes = depth)
    let order: Vec<usize> = {
        // Kahn over enabled conns
        let mut indeg = vec![0usize; n_upper];
        let mut outs: Vec<Vec<usize>> = vec![Vec::new(); n_upper];
        for c in &g.conns {
            if c.enabled && c.in_id < n_upper && c.out_id < n_upper {
                if !outs[c.in_id].contains(&c.out_id) {
                    outs[c.in_id].push(c.out_id);
                    indeg[c.out_id] += 1;
                }
            }
        }
        let mut stack: Vec<usize> = (0..n_upper)
            .filter(|&i| indeg[i] == 0 && g.nodes.iter().any(|n| n.id == i))
            .collect();
        let mut order = Vec::with_capacity(g.nodes.len());
        while let Some(x) = stack.pop() {
            order.push(x);
            for &o in &outs[x] {
                indeg[o] -= 1;
                if indeg[o] == 0 {
                    stack.push(o);
                }
            }
        }
        order
    };
    for id in order {
        if ready[id] {
            continue;
        }
        let mut acc = 0.0f32;
        for c in &g.conns {
            if c.enabled && c.out_id == id {
                if c.in_id < n_upper && ready[c.in_id] {
                    acc += c.w * value[c.in_id];
                }
            }
        }
        // hidden/output activation (tanh)
        value[id] = acc.tanh();
        ready[id] = true;
    }
    // outputs: node ids n_in..n_in+8 in input-slot order? We defined output
    // node ids 93..101 as action slots (see trainer init).
    for (k, n) in g.nodes.iter().filter(|n| n.kind == NodeKind::Output).enumerate() {
        if k < 8 {
            out[k] = if n.id < n_upper { value[n.id] } else { 0.0 };
        }
    }
    // ensure all 8 slots filled even if genome lost outputs (cannot happen)
    for v in out.iter_mut() {
        if v.is_nan() {
            *v = 0.0;
        }
    }
}
