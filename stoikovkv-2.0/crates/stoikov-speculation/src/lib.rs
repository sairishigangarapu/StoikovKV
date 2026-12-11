//! Matryoshka Self-Speculative Decoding Engine (`stoikov-speculation`),
//! 1:1 reconstruction of `src/stoikov_kv/matryoshka_spec.py`.
//!
//! Features:
//! - Fast greedy verification path with adaptive `dyn_gamma`
//! - Strict Leviathan modified rejection sampling (`min(1, p(x)/q(x))` + residual `norm(relu(p - q))`)
//! - Avellaneda–Stoikov volatility early draft stop (`margin < 0.15 * tanh(half_spread)`)
//! - `O(1)` rollback via `StoikovKVCache::crop()`

use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::time::Instant;
use stoikov_cache::StoikovKVCache;
use stoikov_core::{StoikovError, StoikovResult};
use stoikov_models::sampling::argmax;
use stoikov_models::CausalLm;
use stoikov_quant::stoikov_control_step;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatryoshkaSpecConfig {
    pub gamma_spec: usize,
    pub draft_atoms: usize,
    pub verify_atoms: usize,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
    pub strict_rejection_sampling: bool,
    pub do_sample: bool,
    pub stoikov_volatility_stop: bool,
    pub gamma_risk: f64,
    pub kappa_draft: f64,
}

impl Default for MatryoshkaSpecConfig {
    fn default() -> Self {
        Self {
            gamma_spec: 4,
            draft_atoms: 4,
            verify_atoms: 16,
            max_new_tokens: 32,
            temperature: 0.0,
            top_k: 32,
            seed: 42,
            strict_rejection_sampling: true,
            do_sample: false,
            stoikov_volatility_stop: true,
            gamma_risk: 0.5,
            kappa_draft: 1.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatryoshkaSpecResult {
    pub generated_ids: Vec<usize>,
    pub num_generated_tokens: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub acceptance_rate: f64,
    pub verify_cycles: usize,
    pub tokens_per_sec: f64,
    pub elapsed_s: f64,
}

/// Runs Matryoshka self-speculative generation over `model` and `cache`.
pub fn matryoshka_speculative_generate(
    model: &dyn CausalLm,
    prompt_ids: &[usize],
    cache: &mut StoikovKVCache,
    cfg: &MatryoshkaSpecConfig,
) -> StoikovResult<MatryoshkaSpecResult> {
    if prompt_ids.len() < 2 {
        return Err(StoikovError::Validation(
            "matryoshka_speculative_generate requires prompt_len >= 2".into(),
        ));
    }
    let vocab = model.vocab_size();
    let eos = model.eos_token_id();
    let eff_verify = cfg.verify_atoms.min(cache.config.s_budget).max(1);
    let eff_draft = cfg.draft_atoms.min(eff_verify).max(1);
    let gamma_spec = cfg.gamma_spec.max(1);

    // 1. Prefill prompt at verify_atoms, then crop to prompt_len - 1
    cache.set_matryoshka_mode(eff_verify);
    let _ = model.forward_with_cache(prompt_ids, cache, false)?;
    let prefix_base = prompt_ids.len() - 1;
    cache.crop(prefix_base)?;
    cache.cumulative_bytes_read = 0;

    let mut last_token = *prompt_ids.last().unwrap();
    let mut generated = Vec::with_capacity(cfg.max_new_tokens);
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut verify_cycles = 0usize;
    let mut dyn_gamma = gamma_spec;
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);

    let t0 = Instant::now();
    let fast_greedy = cfg.strict_rejection_sampling && (!cfg.do_sample || cfg.temperature <= 0.0);

    while generated.len() < cfg.max_new_tokens {
        let remaining = cfg.max_new_tokens - generated.len();
        let cur_gamma = dyn_gamma.min(remaining).max(1);
        let base_cache_len = cache.get_seq_length(0);

        // 2. Draft phase at `draft_atoms`
        cache.set_matryoshka_mode(eff_draft);
        let mut draft_tokens = Vec::with_capacity(cur_gamma);
        let mut draft_dists: Vec<Vec<f32>> = Vec::new();
        let mut cur_tok = last_token;

        for _ in 0..cur_gamma {
            let logits = model.forward_with_cache(&[cur_tok], cache, false)?;
            if fast_greedy {
                let tok = argmax(&logits);
                draft_tokens.push(tok);
                cur_tok = tok;
            } else {
                let q_dist = logits_to_probs(&logits, cfg.temperature, cfg.top_k);
                let (top1, top2) = top2_probs(&q_dist);
                let tok = sample_from_probs(&q_dist, &mut rng);
                draft_tokens.push(tok);
                draft_dists.push(q_dist);
                cur_tok = tok;

                if cfg.stoikov_volatility_stop {
                    let margin = (top1 - top2).clamp(0.0, 1.0) as f64;
                    let sigma_sq = 1.0 - margin * margin;
                    let (_, hs) =
                        stoikov_control_step(0.0, sigma_sq, cfg.gamma_risk, cfg.kappa_draft);
                    if margin < 0.15 * hs.tanh() {
                        break;
                    }
                }
            }
            if cur_tok == eos {
                break;
            }
        }
        let n_draft = draft_tokens.len();
        total_drafted += n_draft;

        // 3. Rollback cache to `base_cache_len` and verify `[last_token, draft_0..draft_{n-1}]` in 1 pass
        cache.crop(base_cache_len)?;
        cache.set_matryoshka_mode(eff_verify);
        let mut verify_in = Vec::with_capacity(1 + n_draft);
        verify_in.push(last_token);
        verify_in.extend_from_slice(&draft_tokens);
        let all_logits = model.forward_with_cache(&verify_in, cache, true)?;
        verify_cycles += 1;

        // 4. Accept / reject & O(1) rollback
        let mut n_accepted = 0usize;
        let mut bonus_token: Option<usize> = None;

        for j in 0..n_draft {
            let p_logits = &all_logits[j * vocab..(j + 1) * vocab];
            let d_tok = draft_tokens[j];
            if fast_greedy {
                let target_tok = argmax(p_logits);
                if target_tok == d_tok {
                    generated.push(d_tok);
                    n_accepted += 1;
                    if d_tok == eos || generated.len() >= cfg.max_new_tokens {
                        break;
                    }
                } else {
                    bonus_token = Some(target_tok);
                    break;
                }
            } else {
                let p_dist = logits_to_probs(p_logits, cfg.temperature, cfg.top_k);
                let q_dist = &draft_dists[j];
                let p_val = p_dist[d_tok];
                let q_val = q_dist[d_tok].max(1e-12);
                let accept_prob = (p_val / q_val).min(1.0);
                let u: f32 = rng.gen();
                if u <= accept_prob {
                    generated.push(d_tok);
                    n_accepted += 1;
                    if d_tok == eos || generated.len() >= cfg.max_new_tokens {
                        break;
                    }
                } else {
                    // Residual distribution norm(relu(p - q))
                    let mut resid: Vec<f32> = p_dist
                        .iter()
                        .zip(q_dist.iter())
                        .map(|(&p, &q)| (p - q).max(0.0))
                        .collect();
                    let rsum: f32 = resid.iter().sum();
                    let corr = if rsum > 1e-12 {
                        for r in &mut resid {
                            *r /= rsum;
                        }
                        sample_from_probs(&resid, &mut rng)
                    } else {
                        argmax(p_logits)
                    };
                    bonus_token = Some(corr);
                    break;
                }
            }
        }

        total_accepted += n_accepted;

        if let Some(btok) = bonus_token {
            cache.crop(base_cache_len + n_accepted + 1)?;
            if generated.len() < cfg.max_new_tokens {
                generated.push(btok);
            }
            last_token = btok;
            dyn_gamma = (n_accepted + 2).min(gamma_spec).max(2);
        } else if n_accepted == n_draft && generated.len() < cfg.max_new_tokens {
            // All drafts accepted -> emit bonus token from final verify position
            let last_logits = &all_logits[n_draft * vocab..(n_draft + 1) * vocab];
            let btok = if fast_greedy {
                argmax(last_logits)
            } else {
                let pd = logits_to_probs(last_logits, cfg.temperature, cfg.top_k);
                sample_from_probs(&pd, &mut rng)
            };
            generated.push(btok);
            last_token = btok;
            dyn_gamma = (dyn_gamma + 2).min(gamma_spec);
        } else {
            break;
        }

        if last_token == eos {
            break;
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
    let n_gen = generated.len();
    Ok(MatryoshkaSpecResult {
        generated_ids: generated,
        num_generated_tokens: n_gen,
        total_drafted,
        total_accepted,
        acceptance_rate: total_accepted as f64 / total_drafted.max(1) as f64,
        verify_cycles,
        tokens_per_sec: n_gen as f64 / elapsed_s,
        elapsed_s,
    })
}

fn logits_to_probs(logits: &[f32], temperature: f32, top_k: usize) -> Vec<f32> {
    let inv_t = 1.0 / temperature.max(1e-5);
    let mut scaled: Vec<f32> = logits.iter().map(|&x| x * inv_t).collect();
    if top_k > 0 && top_k < scaled.len() {
        let mut sorted = scaled.clone();
        sorted.select_nth_unstable_by(top_k - 1, |a, b| {
            b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)
        });
        let thresh = sorted[top_k - 1];
        for s in &mut scaled {
            if *s < thresh {
                *s = f32::NEG_INFINITY;
            }
        }
    }
    let mx = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = scaled.iter().map(|&x| (x - mx).exp()).collect();
    let sum: f32 = probs.iter().sum::<f32>().max(1e-12);
    for p in &mut probs {
        *p /= sum;
    }
    probs
}

fn top2_probs(probs: &[f32]) -> (f32, f32) {
    let mut t1 = 0.0f32;
    let mut t2 = 0.0f32;
    for &p in probs {
        if p > t1 {
            t2 = t1;
            t1 = p;
        } else if p > t2 {
            t2 = p;
        }
    }
    (t1, t2)
}

fn sample_from_probs<R: Rng>(probs: &[f32], rng: &mut R) -> usize {
    let u: f32 = rng.gen();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u <= acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stoikov_cache::StoikovCacheConfig;
    use stoikov_calibration::create_mock_artifacts;
    use stoikov_models::{FallbackQwen2Config, FallbackQwen2ForCausalLM};

    #[test]
    fn greedy_matryoshka_matches_exact_autoregressive_target() {
        let m_cfg = FallbackQwen2Config {
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            vocab_size: 512,
            ..FallbackQwen2Config::default()
        };
        let model = FallbackQwen2ForCausalLM::new(m_cfg, 42);
        let art = create_mock_artifacts(2, 2, 16, 4, 32, 0.1, 42).unwrap();

        let prompt = vec![2, 10, 20, 30, 40, 50];

        // 1. Exact autoregressive greedy target at verify_atoms=8
        let mut ref_cache = StoikovKVCache::new(
            art.clone(),
            StoikovCacheConfig {
                n_b: 64,
                s_budget: 8,
                ..StoikovCacheConfig::default()
            },
        )
        .unwrap();
        let mut ref_tokens = Vec::new();
        let logits0 = model
            .forward_with_cache(&prompt, &mut ref_cache, false)
            .unwrap();
        let mut next = argmax(&logits0);
        ref_tokens.push(next);
        for _ in 1..8 {
            let l = model
                .forward_with_cache(&[next], &mut ref_cache, false)
                .unwrap();
            next = argmax(&l);
            ref_tokens.push(next);
        }

        // 2. Matryoshka speculative greedy
        let mut spec_cache = StoikovKVCache::new(
            art,
            StoikovCacheConfig {
                n_b: 64,
                s_budget: 8,
                ..StoikovCacheConfig::default()
            },
        )
        .unwrap();
        let spec_cfg = MatryoshkaSpecConfig {
            gamma_spec: 4,
            draft_atoms: 4,
            verify_atoms: 8,
            max_new_tokens: 8,
            temperature: 0.0,
            do_sample: false,
            strict_rejection_sampling: true,
            ..MatryoshkaSpecConfig::default()
        };
        let res =
            matryoshka_speculative_generate(&model, &prompt, &mut spec_cache, &spec_cfg).unwrap();
        assert_eq!(res.generated_ids, ref_tokens);
    }
}
