//! Deterministic token sampling (Greedy, Temperature, Top-K, Top-P nucleus, Repetition Penalty).

/// Sampling configuration. `temperature == 0.0 && repeat_penalty == 1.0` uses the 4-byte GPU greedy argmax path.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self::greedy()
    }
}

impl SamplerConfig {
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            seed: 42,
        }
    }

    pub fn is_pure_greedy(&self) -> bool {
        self.temperature <= 0.0 && (self.repeat_penalty - 1.0).abs() < 1e-6
    }
}

/// Stateful token sampler backed by a deterministic SplitMix64 PRNG.
#[derive(Clone, Debug)]
pub struct Sampler {
    cfg: SamplerConfig,
    rng_state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        Self {
            cfg,
            rng_state: cfg.seed,
        }
    }

    pub fn config(&self) -> &SamplerConfig {
        &self.cfg
    }

    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Samples the next token ID from `logits` given previously emitted `history`.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        assert!(!logits.is_empty(), "logits must not be empty");
        let mut adj = logits.to_vec();

        if (self.cfg.repeat_penalty - 1.0).abs() >= 1e-6 && !history.is_empty() {
            let p = self.cfg.repeat_penalty;
            for &tok in history {
                if let Some(slot) = adj.get_mut(tok as usize) {
                    if *slot > 0.0 {
                        *slot /= p;
                    } else {
                        *slot *= p;
                    }
                }
            }
        }

        if self.cfg.temperature <= 0.0 {
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in adj.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = idx;
                }
            }
            return best_id as u32;
        }

        let inv_temp = 1.0 / self.cfg.temperature;
        let mut candidates: Vec<(usize, f32)> = adj
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_temp))
            .collect();

        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        if self.cfg.top_k > 0 && self.cfg.top_k < candidates.len() {
            candidates.truncate(self.cfg.top_k);
        }

        let max_logit = candidates[0].1;
        let mut probs: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
        let mut sum_exp = 0.0f32;
        for &(idx, val) in &candidates {
            let e = (val - max_logit).exp();
            sum_exp += e;
            probs.push((idx, e));
        }
        if sum_exp <= 0.0 {
            return candidates[0].0 as u32;
        }
        for p in &mut probs {
            p.1 /= sum_exp;
        }

        if self.cfg.top_p > 0.0 && self.cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cutoff = probs.len();
            for (i, &(_, p)) in probs.iter().enumerate() {
                cum += p;
                if cum >= self.cfg.top_p {
                    cutoff = i + 1;
                    break;
                }
            }
            probs.truncate(cutoff.max(1));
            let renorm: f32 = probs.iter().map(|x| x.1).sum();
            if renorm > 0.0 {
                for p in &mut probs {
                    p.1 /= renorm;
                }
            }
        }

        let u = self.next_f32();
        let mut cdf = 0.0f32;
        for &(idx, p) in &probs {
            cdf += p;
            if u < cdf {
                return idx as u32;
            }
        }
        probs.last().map_or(0, |x| x.0 as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_repetition_penalty_and_seeded_sampling() {
        let logits = [1.0f32, 3.0, 2.5, 0.5];
        let mut greedy = Sampler::new(SamplerConfig::greedy());
        assert_eq!(greedy.sample(&logits, &[]), 1);

        let mut pen = Sampler::new(SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 2.0,
            seed: 1,
        });
        // Token 1 becomes 3.0 / 2.0 = 1.5 < 2.5 (token 2)
        assert_eq!(pen.sample(&logits, &[1]), 2);

        let cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
            repeat_penalty: 1.0,
            seed: 12345,
        };
        let mut s1 = Sampler::new(cfg);
        let mut s2 = Sampler::new(cfg);
        let seq1: Vec<u32> = (0..10).map(|_| s1.sample(&logits, &[])).collect();
        let seq2: Vec<u32> = (0..10).map(|_| s2.sample(&logits, &[])).collect();
        assert_eq!(seq1, seq2);
        assert!(seq1.iter().all(|&t| t < 3));
    }
}
