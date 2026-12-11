//! Token sampling (`temperature`, `top_k`, `top_p`, repetition penalty, EOS handling).

use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub eos_token_ids: Vec<usize>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 50,
            top_p: 0.9,
            repetition_penalty: 1.0,
            eos_token_ids: vec![0, 1],
        }
    }
}

/// Samples the next token from `logits` using greedy (`temperature <= 0.0`) or top-k/top-p softmax.
pub fn sample_next_token<R: Rng>(
    logits: &[f32],
    params: &SamplingParams,
    recent_tokens: &[usize],
    rng: &mut R,
) -> usize {
    if logits.is_empty() {
        return 0;
    }
    let mut scores = logits.to_vec();

    if params.repetition_penalty > 1.0 {
        for &tok in recent_tokens {
            if tok < scores.len() {
                if scores[tok] > 0.0 {
                    scores[tok] /= params.repetition_penalty;
                } else {
                    scores[tok] *= params.repetition_penalty;
                }
            }
        }
    }

    if params.temperature <= 0.0 {
        return argmax(&scores);
    }

    let inv_t = 1.0 / params.temperature.max(1e-5);
    for s in &mut scores {
        *s *= inv_t;
    }

    let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    if params.top_k > 0 && params.top_k < indexed.len() {
        indexed.truncate(params.top_k);
    }

    let max_s = indexed[0].1;
    let mut probs: Vec<(usize, f32)> = indexed
        .iter()
        .map(|&(id, s)| (id, (s - max_s).exp()))
        .collect();
    let sum_p: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-12);
    for p in &mut probs {
        p.1 /= sum_p;
    }

    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let re_sum: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        for p in &mut probs {
            p.1 /= re_sum;
        }
    }

    let u: f32 = rng.gen();
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if u <= acc {
            return id;
        }
    }
    probs[0].0
}

pub fn argmax(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}
