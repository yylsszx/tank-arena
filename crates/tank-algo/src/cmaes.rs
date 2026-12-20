//! CMA-ES (diagonal / sep variant, IPOP restarts) over fixed MLP weights.
//!
//! The covariance adaptation works on the diagonal only (sep-CMA-ES style,
//! coefficient scaling by n) which keeps memory at O(n) — full C would need
//! O(n²) ≈ 10 MB for a 3.3k-param net and would not get enough samples to
//! adapt it anyway at our evaluation budgets.

use crate::common::{eval_individual, EvoPool, FitReport};
use crate::policy::{MlpPolicy, PolicySnapshot};
use serde_json::json;
use tank_core::config::{GameConfig, OBS_DIM};
use tank_core::rng::Rng;
use tank_nn::dense::Act;
use tank_nn::mlp::Mlp;

/// Param-agnostic diagonal CMA-ES core. MAX-fitness convention
/// (better first). n = dimension.
pub struct CmaCore {
    pub n: usize,
    pub lambda: usize,
    pub mu: usize,
    weights: Vec<f32>,
    pub mueff: f32,
    pub m: Vec<f32>,
    pub sigma: f32,
    pub d: Vec<f32>,
    pc: Vec<f32>,
    ps: Vec<f32>,
    cc: f32,
    cs: f32,
    c1: f32,
    cmu: f32,
    ds: f32,
    chi_n: f32,
    last_z: Vec<Vec<f32>>,
    last_y: Vec<Vec<f32>>,
    pub evals: u64,
}

impl CmaCore {
    pub fn new(n: usize, lambda: usize, m0: Vec<f32>, sigma0: f32) -> CmaCore {
        let mu = lambda / 2;
        let mut w: Vec<f32> = (0..mu)
            .map(|i| ((lambda as f32 / 2.0 + 1.0).ln() - ((i + 1) as f32).ln()))
            .collect();
        let wsum: f32 = w.iter().sum();
        for v in &mut w {
            *v /= wsum;
        }
        let mueff = 1.0 / w.iter().map(|x| x * x).sum::<f32>().max(1e-12);
        let nf = n as f32;
        // sep scaling: c1, cmu multiplied by n relative to standard CMA
        let c1 = 2.0 * nf / ((nf + 1.3) * (nf + 1.3) + mueff);
        let cmu = (2.0 * nf * (mueff - 2.0 + 1.0 / mueff) / ((nf + 2.0) * (nf + 2.0) + mueff)).min(1.0 - c1 - 1e-6);
        CmaCore {
            n,
            lambda,
            mu,
            weights: w,
            mueff,
            m: m0,
            sigma: sigma0,
            d: vec![1.0; n],
            pc: vec![0.0; n],
            ps: vec![0.0; n],
            cc: (4.0 + mueff / nf) / (nf + 4.0 + 2.0 * mueff / nf),
            cs: (mueff + 2.0) / (nf + mueff + 3.0),
            c1,
            cmu,
            ds: 1.0 + 2.0 * (((mueff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + (mueff + 2.0) / (nf + mueff + 3.0),
            chi_n: nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf)),
            last_z: Vec::new(),
            last_y: Vec::new(),
            evals: 0,
        }
    }

    /// Draw one sample; call `lambda` times per generation.
    pub fn sample(&mut self, rng: &mut Rng) -> Vec<f32> {
        let z: Vec<f32> = (0..self.n).map(|_| rng.normal()).collect();
        let y: Vec<f32> = (0..self.n).map(|i| self.d[i] * z[i]).collect();
        let x: Vec<f32> = (0..self.n).map(|i| self.m[i] + self.sigma * y[i]).collect();
        self.last_z.push(z);
        self.last_y.push(y);
        self.evals += 1;
        x
    }

    pub fn begin_gen(&mut self) {
        self.last_z.clear();
        self.last_y.clear();
    }

    /// `ranked` = (fitness, sample_index) sorted BEST-FIRST (max fitness).
    pub fn update(&mut self, ranked: &[(f32, usize)]) {
        let k = ranked.len().min(self.mu);
        // weighted means of y and z over the μ best
        let mut ymean = vec![0.0f32; self.n];
        let mut zmean = vec![0.0f32; self.n];
        let mut wsum = 0.0f32;
        for i in 0..k {
            let (f, idx) = ranked[i];
            if !f.is_finite() {
                continue;
            }
            let w = self.weights[i];
            wsum += w;
            for j in 0..self.n {
                ymean[j] += w * self.last_y[idx][j];
                zmean[j] += w * self.last_z[idx][j];
            }
        }
        if wsum > 1e-9 {
            for j in 0..self.n {
                ymean[j] /= wsum;
                zmean[j] /= wsum;
            }
        }
        // mean move
        for j in 0..self.n {
            self.m[j] += self.sigma * ymean[j];
        }
        // paths
        let cs = self.cs;
        let sn = (cs * (2.0 - cs) * self.mueff).sqrt();
        let ps_n = (self.ps.iter().map(|v| v * v).sum::<f32>()).sqrt();
        for j in 0..self.n {
            self.ps[j] = (1.0 - cs) * self.ps[j] + sn * zmean[j];
        }
        let ps_norm = (self.ps.iter().map(|v| v * v).sum::<f32>()).sqrt();
        let h_sig = ps_norm / self.chi_n < 1.4 + 2.0 / (self.n as f32 + 1.0);
        let cc = self.cc;
        let cn = (cc * (2.0 - cc) * self.mueff).sqrt() * if h_sig { 1.0 } else { 0.0 };
        for j in 0..self.n {
            self.pc[j] = (1.0 - cc) * self.pc[j] + cn * ymean[j];
        }
        let _ = ps_n;
        // diagonal covariance update
        // C_i ← (1−c1−cmu)C_i + c1(pc_i² + (1−h)cc(2−cc)C_i) + cmu Σ w y²
        for i in 0..self.n {
            let c = self.d[i] * self.d[i];
            let mut acc = 0.0f32;
            for r in 0..k {
                let (f, idx) = ranked[r];
                if !f.is_finite() {
                    continue;
                }
                let w = self.weights[r];
                let yy = self.last_y[idx][i];
                acc += w * yy * yy;
            }
            let mut newc = (1.0 - self.c1 - self.cmu) * c;
            newc += self.c1 * (self.pc[i] * self.pc[i] + (1.0 - h_sig as i32 as f32) * cc * (2.0 - cc) * c);
            newc += self.cmu * acc;
            self.d[i] = newc.max(1e-14).sqrt();
        }
        // step size
        let ratio = ps_norm / self.chi_n;
        self.sigma *= (self.cs / self.ds * (ratio - 1.0)).exp();
        self.sigma = self.sigma.clamp(1e-12, 8.0);
    }

    pub fn exhausted(&self) -> bool {
        self.sigma * self.d.iter().cloned().fold(0.0f32, f32::max) < 1e-10
    }

    pub fn restart(&mut self, m0: Vec<f32>, sigma0: f32, lambda: usize) {
        let n = self.n;
        *self = CmaCore::new(n, lambda, m0, sigma0);
    }
}

#[derive(Clone)]
pub struct CmaesConfig {
    pub lambda: usize,
    pub matches_per_ref: usize,
    pub sigma0: f32,
    pub total_gens: u32,
    pub stagnation: u32,
    pub max_restarts: u32,
    pub seed: u64,
}

impl Default for CmaesConfig {
    fn default() -> Self {
        CmaesConfig {
            lambda: 28,
            matches_per_ref: 2,
            sigma0: 0.25,
            total_gens: 200,
            stagnation: 25,
            max_restarts: 3,
            seed: 20,
        }
    }
}

pub struct CmaesTrainer {
    pub cfg: CmaesConfig,
    pub game: GameConfig,
    pub rng: Rng,
    pub core: CmaCore,
    pub template: Mlp, // [93, 32, 8]
    pub pool: EvoPool,
    pub maps: Vec<usize>,
    pub gen: u32,
    pub restarts: u32,
    pub since_best: u32,
    pub best_ever: Option<(Vec<f32>, f32)>,
    pub best_gen_fit: f32,
    pub hist: Vec<serde_json::Value>,
    pub steps: u64,
    lambda_now: usize,
}

impl CmaesTrainer {
    pub fn new(cfg: CmaesConfig, game: GameConfig, pool: EvoPool) -> CmaesTrainer {
        let mut rng = Rng::new(cfg.seed);
        let template = Mlp::new(&[OBS_DIM, 32, 8], &[Act::Tanh, Act::Linear], &mut rng);
        let n = template.n_params();
        let m0 = template.params();
        let lambda = cfg.lambda;
        let core = CmaCore::new(n, lambda, m0.clone(), cfg.sigma0);
        CmaesTrainer {
            cfg,
            game,
            rng,
            core,
            template,
            pool,
            maps: vec![0, 1, 2],
            gen: 0,
            restarts: 0,
            since_best: 0,
            best_ever: None,
            best_gen_fit: f32::NEG_INFINITY,
            hist: Vec::new(),
            steps: 0,
            lambda_now: lambda,
        }
    }

    fn mk_policy(&self, x: &[f32]) -> Box<dyn tank_core::policy::Policy> {
        let mut m = self.template.clone();
        m.set_params(x);
        Box::new(MlpPolicy::new(m, "cmaes"))
    }

    pub fn step_gen(&mut self) {
        // sample & evaluate
        self.core.begin_gen();
        let mut results: Vec<(f32, usize)> = Vec::with_capacity(self.lambda_now);
        let mut samples: Vec<Vec<f32>> = Vec::with_capacity(self.lambda_now);
        let mut env_steps = 0u64;
        for i in 0..self.lambda_now {
            let x = self.core.sample(&mut self.rng);
            let xi = x.clone();
            samples.push(x);
            let rep = eval_individual(
                &|| self.mk_policy(&xi),
                &self.pool,
                self.cfg.matches_per_ref,
                &self.maps,
                Rng::mix_seed(&[self.cfg.seed, self.gen as u64, i as u64]),
                &self.game,
            );
            env_steps += rep.env_steps;
            results.push((rep.fitness, i));
        }
        results.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let gen_best = results[0].0;
        if self.best_ever.as_ref().map_or(true, |b| gen_best > b.1) {
            self.best_ever = Some((samples[results[0].1].clone(), gen_best));
        }
        // update CMA (consumes last_y / last_z)
        self.core.update(&results);
        self.steps += env_steps;
        if gen_best > self.best_gen_fit {
            self.best_gen_fit = gen_best;
            self.since_best = 0;
        } else {
            self.since_best += 1;
        }
        self.hist.push(json!({
            "gen": self.gen,
            "best": gen_best,
            "sigma": self.core.sigma,
            "dmax": self.core.d.iter().cloned().fold(0.0f32, f32::max),
            "dmin": self.core.d.iter().cloned().fold(f32::INFINITY, f32::min),
        }));
        // restart logic (IPOP)
        let need_restart = self.since_best > self.cfg.stagnation || self.core.exhausted();
        if need_restart && self.restarts <= self.cfg.max_restarts {
            self.restarts += 1;
            self.since_best = 0;
            self.best_gen_fit = f32::NEG_INFINITY;
            self.lambda_now = (self.lambda_now * 2).min(112);
            let mut r2 = Rng::new(Rng::mix_seed(&[self.cfg.seed, self.gen as u64, 0x99]));
            let fresh = Mlp::new(&[OBS_DIM, 32, 8], &[Act::Tanh, Act::Linear], &mut r2);
            self.core.restart(fresh.params(), self.cfg.sigma0, self.lambda_now);
        }
        self.gen += 1;
    }

    pub fn snapshot_best(&self, name: &str) -> PolicySnapshot {
        let (x, fit) = self
            .best_ever
            .clone()
            .unwrap_or_else(|| (self.core.m.clone(), self.best_gen_fit));
        let mut m = self.template.clone();
        m.set_params(&x);
        PolicySnapshot {
            algo: "cmaes".into(),
            name: name.to_string(),
            mode: "1v1".into(),
            params: json!({ "mlp": m.to_json_value() }),
            meta: json!({
                "gens": self.gen,
                "restarts": self.restarts,
                "fitness": fit,
            }),
        }
    }

    pub fn done(&self) -> bool {
        self.gen >= self.cfg.total_gens
    }

    pub fn stats(&self) -> serde_json::Value {
        json!({
            "gen": self.gen,
            "gens_total": self.cfg.total_gens,
            "restarts": self.restarts,
            "sigma": self.core.sigma,
            "best": self.best_ever.as_ref().map(|b| b.1),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct CMA-ES core tests on classic functions (minimization wrapped
    /// into MAX fitness = −f).
    fn optimize(f: impl Fn(&[f32]) -> f32, n: usize, gens: usize, lambda: usize) -> (f32, Vec<f32>) {
        let mut rng = Rng::new(1234);
        let m0 = vec![0.0f32; n];
        let mut core = CmaCore::new(n, lambda, m0, 0.3);
        let mut best = (f32::NEG_INFINITY, vec![0.0f32; n]);
        for _g in 0..gens {
            core.begin_gen();
            let mut ranked = Vec::new();
            let mut xs = Vec::new();
            for i in 0..core.lambda {
                let x = core.sample(&mut rng);
                let fit = -f(&x);
                ranked.push((fit, i));
                xs.push(x);
            }
            ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            if ranked[0].0 > best.0 {
                best = (ranked[0].0, xs[ranked[0].1].clone());
            }
            core.update(&ranked);
        }
        (best.0, best.1)
    }

    #[test]
    fn sphere_converges() {
        let f = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
        let (best, _) = optimize(f, 20, 300, 24);
        // best fitness = −f → f = −best
        let f_final = -best;
        assert!(f_final < 1e-8, "sphere not converged: {f_final}");
    }

    #[test]
    fn ellipsoid_adapts_diagonal() {
        let n = 20;
        let f = move |x: &[f32]| {
            let mut s = 0.0f32;
            for (i, v) in x.iter().enumerate() {
                let c = 10f32.powf(6.0 * i as f32 / (n - 1) as f32);
                s += c * v * v;
            }
            s
        };
        let f0 = {
            let probe = [0.3f32; 20];
            f(&probe)
        };
        let (best, _) = optimize(f, 20, 600, 24);
        let f_final = -best;
        assert!(f_final < 1e-4 * f0, "ellipsoid slow: {f_final} vs f0 {f0}");
    }
}
