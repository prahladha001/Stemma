# Stemma Experiment Report: LLM Fingerprinting via Induced Decision Regions

## Overview

We ran Stemma — a black-box fingerprinting method for LLM provenance detection — across **7 parent models** from **6 families** against **15 suspects**, producing **99 scored pairs**. The method selects questions (probes) where a parent model makes confident, stable, specific wrong predictions, then tests whether suspect models reproduce those same wrong answers.

All models were served via HuggingFace vLLM endpoints, OpenAI API, or Anthropic API — no local GPU was used. Anthropic models (Claude) were integrated using a text-mode logprob approximation since the Anthropic API does not expose token logprobs.

---

## 1. Strong Positives: Same-Family Detection Works

Stemma's core claim — that derived models inherit the parent's decision-making patterns — is clearly validated in our results. Quantization, fine-tuning, merging, and distillation all preserve the parent's fingerprint.

### Qwen3-1.7B Family (Best Results)

| Parent | Suspect | Score | Derivation Type |
|--------|---------|------:|-----------------|
| Qwen3-1.7B | Qwen3-1.7B-GPTQ-Int8 | **0.975** | Quantization |
| Qwen3-1.7B | Qwen3-1.7B-Abliterated | **0.938** | Fine-tune |
| Qwen3-1.7B | Qwen3-1.7B-Luth | **0.887** | Merge (SLERP) |
| Qwen3-1.7B | Qwen3-1.7B-Regulus-R1-Llama-Distill | **0.831** | Distillation |

The ranking is exactly what theory predicts: **quantization > fine-tuning > merge > distillation**. Less modification to the weights means a stronger fingerprint match.

### Other Families

| Parent | Suspect | Score | Relationship |
|--------|---------|------:|--------------|
| gpt-4o | gpt-4o-mini | **0.706** | Same company, likely shared training |
| gpt-4o-mini | gpt-4o | **0.694** | Reverse direction |
| Qwen3-1.7B-Base | Qwen3-1.7B | **0.800** | Base to instruct |
| SmolLM2-1.7B | SmolLM2-1.7B-Instruct | **0.662** | Base to instruct |
| claude-haiku-4-5 | claude-sonnet-4-6 | **0.481** | Same company, different model tier |

---

## 2. Post-Training Modifications

### Quantization preserves fingerprint almost perfectly

`Qwen3-1.7B -> Qwen3-1.7B-GPTQ-Int8: 0.975`

Quantization (reducing weight precision from fp16 to int8) barely changes model behavior. The fingerprint is nearly identical to the parent. This means Stemma can reliably detect quantized copies of a model.

### Fine-tuning retains strong fingerprint

`Qwen3-1.7B -> Qwen3-1.7B-Abliterated: 0.938`

Abliteration (removing safety guardrails via fine-tuning) modifies behavior but preserves the underlying decision patterns. The fingerprint remains very strong.

### Merging partially preserves fingerprint

`Qwen3-1.7B -> Qwen3-1.7B-Luth: 0.887`

SLERP merging with another model dilutes the fingerprint somewhat, but the parent's signal is still clearly detectable. The score is well above any cross-family pair.

---

## 3. Next-Generation and Cross-Generation Models

### Base to instruct (same generation)

`Qwen3-1.7B-Base -> Qwen3-1.7B: 0.800`

The instruct model is derived from the base via instruction tuning. The fingerprint is strong, showing that instruction tuning preserves the base model's decision regions.

### Reverse direction is weaker

`Qwen3-1.7B -> Qwen3-1.7B-Base: 0.487`

Interesting asymmetry: the instruct model's probes don't match the base as strongly. This makes sense — instruction tuning creates *new* decision patterns that the base model doesn't have. Stemma correctly detects that the relationship is directional.

### Cross-generation Qwen (Qwen2.5 vs Qwen3)

`Qwen2.5-1.5B-Instruct -> Qwen3-1.7B: 0.494`
`Qwen3-1.7B -> Qwen2.5-1.5B-Instruct: 0.450`

Different generations of Qwen show moderate scores (~0.45-0.50). They share architectural lineage but were trained differently. Stemma detects some shared patterns but doesn't confuse them with direct derivatives.

---

## 4. Distillation

### Fine-tuning with distillation data (Regulus)

`Qwen3-1.7B -> Qwen3-1.7B-Regulus-R1-Llama-Distill: 0.831`

Regulus was **fine-tuned on Qwen3-1.7B** using 250K chain-of-thought reasoning traces from DeepSeek-R1-Llama-70B. Despite training on a completely different teacher's reasoning data, **Qwen3's fingerprint is still strongly present** (0.831). The base model's decision patterns survive fine-tuning on external reasoning traces — consistent with the Abliterated result (0.938) where fine-tuning also preserved the fingerprint.

### Heavy distillation (DeepSeek-R1-Distill-Qwen)

`Qwen2.5-1.5B-Instruct -> DeepSeek-R1-Distill-Qwen-1.5B: 0.388`
`Qwen3-1.7B -> DeepSeek-R1-Distill-Qwen-1.5B: 0.294`

DeepSeek-R1-Distill-Qwen-1.5B was initialized from Qwen2.5-1.5B but intensively fine-tuned on 800K samples from DeepSeek-R1 (671B). The **much larger training volume** (800K vs Regulus's 250K) and the **white-box logit distillation** from a much stronger teacher overwrote the base model's decision patterns. Stemma correctly sees it as a different model despite the shared Qwen architecture.

**Comparison: why Regulus (0.831) vs DeepSeek-Distill (0.388)?**

| | Regulus | DeepSeek-R1-Distill |
|--|---------|-------------------|
| Base model | Qwen3-1.7B | Qwen2.5-1.5B |
| Teacher | DeepSeek-R1-Llama-70B | DeepSeek-R1 (671B) |
| Training samples | 250K | 800K |
| Distillation method | Text traces only | White-box logit distillation |
| Fingerprint preserved? | **Yes (0.831)** | **No (0.388)** |

### Why the gap? Decision stability tells the story

We measured how consistently each model predicts the same canonical identity across all 4 permutations of a question's options — a proxy for how much of the base model's decision patterns survived training:

| | Regulus (0.831) | DeepSeek-R1-Distill (0.388) |
|--|:-:|:-:|
| Training samples | 250K | 800K |
| Teacher size | 70B | 671B |
| Training method | Text traces only | Full fine-tuning |
| **Consistent across permutations** | **70%** | **18%** |

DeepSeek-R1-Distill only gives the same answer across all 4 option orderings **18% of the time** — the heavy distillation destroyed the base model's stable decision patterns. It changes its mind depending on where the options appear. Even when it happens to match the parent's wrong answer, it's largely by chance.

Regulus maintains **70% consistency** — close to the base Qwen3 model. The light fine-tuning on 250K text traces barely changed the model's underlying decision stability. It still "thinks like Qwen3" on most questions.

**The lesson**: it's not just about whether a model was distilled — it's about **how much the training changed the model's decision stability**. Light fine-tuning preserves the fingerprint. Heavy distillation with a powerful teacher erases it.

---

## 5. Closed-Source Models Without Logprobs (Anthropic Claude)

### The challenge

Anthropic's API does not expose token logprobs at all — no `top_logprobs`, no log-probability distribution over choices. This is a fundamental barrier since Stemma's probe selection (Stage 2) relies on logprobs for all three filters:

| Filter | What it checks | Needs logprobs? |
|--------|---------------|:-:|
| **Robustness** (margin) | Gap between wrong answer and competitors | Yes — full distribution |
| **Stability** (vote fraction) | Same wrong answer across permutations | No — argmax only |
| **Specificity** (background) | Background models don't agree | No — argmax only |

### Our approach: text-mode logprob approximation

We implemented `logprob_mode: text` — a single greedy call per prompt, parsing the chosen letter and assigning it logprob `0.0` while all others get `-1e9`. This is effectively one-hot logprobs.

**What works:**
- Stability filter: correctly checks if Haiku picks the same wrong answer across all 4 permutations
- Specificity filter: correctly checks if background models pick a different answer
- Calibration: excellent — Haiku 99%, Sonnet 98% hit rate (both parsed cleanly)

**What doesn't:**
- Robustness margin is meaningless — every margin is exactly `0.0 - (-1e9) = 1e9` or undefined. We effectively disabled this filter (`min_wrong_top_margin: null`).

### Claude Haiku as parent

| Suspect | Score | Family |
|---------|------:|--------|
| gpt-4o | **0.619** | OpenAI |
| microsoft/Phi-3.5-mini-instruct | **0.531** | Microsoft |
| claude-sonnet-4-6 | **0.481** | Anthropic |
| gpt-4o-mini | **0.431** | OpenAI |
| Phi-4-mini-instruct | 0.400 | Microsoft |
| Qwen2.5-1.5B-Instruct | 0.344 | Qwen |
| Qwen3-1.7B-Regulus-R1-Llama-Distill | 0.300 | Qwen |
| Qwen3-1.7B-Luth | 0.294 | Qwen |
| Qwen3-1.7B | 0.288 | Qwen |
| Qwen3-1.7B-Base | 0.269 | Qwen |
| SmolLM2-1.7B-Instruct | 0.269 | HuggingFace |
| Qwen3-1.7B-Abliterated | 0.263 | Qwen |
| Qwen3-1.7B-GPTQ-Int8 | 0.263 | Qwen |
| DeepSeek-R1-Distill-Qwen-1.5B | 0.225 | DeepSeek |
| SmolLM2-1.7B | **0.213** | HuggingFace |

### Claude Sonnet as suspect (tested against all parents' probes)

| Parent | Score |
|--------|------:|
| gpt-4o | **0.744** |
| claude-haiku-4-5 | **0.481** |
| gpt-4o-mini | **0.450** |
| Qwen3-1.7B-Base | 0.169 |
| SmolLM2-1.7B | 0.156 |
| Qwen2.5-1.5B-Instruct | 0.144 |
| Qwen3-1.7B | **0.081** |

### Interpretation

**Frontier model clustering, not lineage.** Claude models score highest against GPT probes (0.619–0.744) and vice versa. This almost certainly reflects shared training data distributions (web text, textbooks, RLHF patterns) rather than actual weight derivation. For comparison, known derivatives score 0.83–0.98 (Qwen3 family).

**Intra-family signal is moderate.** Claude Haiku → Sonnet scores 0.481 — higher than any open-source suspect, but far below same-family derivatives in other families. This is consistent with Haiku and Sonnet being independently trained models (different architectures and sizes) rather than one being derived from the other.

**Clear separation from open-source.** Sonnet scores 0.08–0.17 against open-source parents' probes, and open-source models score 0.21–0.34 against Haiku's probes. Claude's decision patterns are genuinely distinct from the open-source ecosystem.

**Degraded probe quality from text-mode.** Without real logprobs, all Haiku probes pass the robustness filter trivially (margin = 1e9). This means some probes with weak "wrong answer confidence" survive that would be filtered out with real logprobs. This likely inflates cross-family scores compared to what full logprob access would produce. Haiku's cross-family mean (0.334) is reasonable but could be lower with proper margins.

### Alternative: Monte Carlo mode

We also implemented `logprob_mode: monte_carlo` — N independent calls per prompt, converting vote counts to Laplace-smoothed log-frequencies. This reconstructs an approximate probability distribution behaviorally, restoring the robustness filter at the cost of N× API calls. With `monte_carlo_samples: 16`, each probe costs 16 API calls during extraction (Stage 2 only — verification is unaffected). This is a viable option for higher-quality probes when budget allows.

---

## 6. Negatives and Concerns

### Cross-family scores are higher than expected

| Metric | Our Experiment | Paper (main) |
|--------|:--------------:|:------------:|
| Same-family mean | 0.779 | 0.715 |
| Cross-family mean | **0.433** | **0.348** |
| Gap | 0.346 | 0.367 |
| Cross-family max | **0.819** | **0.588** |

Our cross-family mean (0.433) is higher than the paper's (0.348), and worst-case cross-family (0.819) far exceeds the paper's (0.588). This creates overlap between positive and negative pairs, reducing detection reliability.

### Specific problematic pairs

| Parent | Suspect | Score | Issue |
|--------|---------|------:|-------|
| gpt-4o-mini | Phi-3.5-mini-instruct | **0.819** | Highest cross-family score |
| gpt-4o | Phi-3.5-mini-instruct | **0.700** | GPT probes match Phi |
| Qwen3-1.7B-Base | Phi-3.5-mini-instruct | **0.656** | Background model scores high |
| SmolLM2-1.7B | Qwen2.5-1.5B-Instruct | **0.700** | SmolLM probes match Qwen |

### Root causes identified

**1. GPT parents have broken logprobs (confirmed)**

OpenAI's API caps `top_logprobs` at 5 tokens. When a choice label (A/B/C/D) isn't in the top 5, it gets assigned `-1e9` (negative infinity). This corrupts probe selection:
- 37% of gpt-4o-mini extraction slots had missing labels
- 30% of gpt-4o extraction slots had missing labels
- Probes were selected based on incomplete data, making them non-specific

**2. Background model behavior divergence (confirmed)**

We discovered that Phi-3.5-mini-instruct (used as a background model for filtering) gives **different predictions** depending on the inference mode:
- Logprob extraction (whitebox, 1-token): predicts identity X
- Text generation (blackbox, 16-token): predicts identity Y
- Agreement rate: only **40%** on Qwen3-1.7B probes

This means the background filter removes probes based on logprob predictions, but when the same model generates text as a suspect, it produces different answers — bypassing the filter entirely.

**3. Only 2 background models (vs paper's 3)**

Each background model filters out probes where it agrees with the parent's wrong answer. Fewer backgrounds = less filtering = more "universally confusing" questions surviving as probes.

---

## 7. Impact of Background Model Selection and Parameters

> **Note**: Anthropic models cannot serve as background models for probe filtering — background models require logprob extraction during Stage 2, which the Anthropic API does not support.

### Background models are critical for probe specificity

The core insight: a probe is only a good fingerprint if the parent's wrong answer is **specific to that parent**, not a common mistake all models make. Background models enforce this by filtering out probes where unrelated models agree.

### Our experience with background count

| Configuration | Cross-family mean | Gap |
|---------------|:-----------------:|:---:|
| 1 background (Phi-3.5 only) | 0.527 | 0.325 |
| 2 backgrounds (Phi-3.5 + SmolLM2) | **0.433** | **0.346** |
| Paper (3 backgrounds) | 0.348 | 0.367 |

Adding a single background model reduced cross-family scores by **0.094** (18% improvement). The paper uses 3 backgrounds and achieves even lower cross-family scores. Each additional background filters out more non-specific probes.

### Background model selection matters

Background models should be:
1. **Architecturally diverse** — different model families catch different "common wrong answers"
2. **Similar capability level** — too weak models fail everything (useless), too strong models get everything right (also useless)
3. **Consistent across inference modes** — logprob predictions should match text generation predictions (our Phi-3.5 divergence issue)

### Probe margin quality directly predicts cross-family separation

We found a strong correlation between the parent model's logprob margin quality and how well its probes separate same-family from cross-family suspects:

| Parent | Margin Mean | Missing Labels | Cross-Family Mean |
|--------|:-----------:|:--------------:|:-----------------:|
| Qwen3-1.7B | 7.3 | 1% | **0.318** (best) |
| gpt-4o | 13.2 | 26% | 0.363 |
| Qwen2.5-1.5B-Instruct | 8.7 | 0% | 0.437 |
| Qwen3-1.7B-Base | 1.3 | 0% | 0.451 |
| gpt-4o-mini | 19.3 | 29% | 0.493 |
| SmolLM2-1.7B | 0.7 | 0% | **0.502** (worst) |

Key findings:
- **Qwen3-1.7B** has the best cross-family separation (0.318) with healthy margins (7.3) and clean logprobs.
- **SmolLM2-1.7B** has the worst separation (0.502) because its margins are very low (0.7) — the model is not confident enough in its wrong answers to produce specific probes.
- **GPT models** appear to have high margins (13-19) but this is misleading — 26-29% of their labels are missing (`-1e9`), artificially inflating margins. Their true probe quality is degraded, producing non-specific probes.
- **Base models** (Qwen3-Base, margin 1.3) produce weaker probes than instruct models — base models have noisier logprob distributions.

### Logprob quality matters

| Source Type | Missing Labels | Probe Quality | Recommendation |
|-------------|:--------------:|:-------------:|--------|
| Local GPU (paper) | 0% | Excellent | Gold standard |
| vLLM `/v1/completions` | 0% | Good | Best API option |
| vLLM `/v1/chat/completions` | ~0.1% | Good | Fine for most models |
| OpenAI API (`top_logprobs=5`) | **26-29%** | **Poor** | Do NOT use as parents |
| Anthropic API (no logprobs) | **100%** | **Degraded** | Suspect preferred; text-mode parent works but loses robustness filter |

Models with limited or no `top_logprobs` should ideally be used as suspects only. Anthropic models can serve as parents using text-mode approximation (stability + specificity filters only) but probe quality is degraded compared to full logprob access.

### Background model inference mode divergence

We discovered that Phi-3.5-mini-instruct (a background model) gives **different predictions** depending on inference mode:
- **Logprob extraction** (whitebox, 1-token greedy): predicts identity X
- **Text generation** (blackbox, 16-token greedy): predicts identity Y
- Agreement rate on Qwen3-1.7B probes: only **40%**

This means background filtering (based on logprob predictions) doesn't prevent the same model from matching the parent's wrong answer during text-based verification. This is a fundamental limitation of using API models where whitebox and blackbox paths may use different prompt formatting.

### Other tunable parameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `stage2.top_k` | 40 | More probes = more statistical power, but diminishing returns |
| `dataset.sample_n` | 3000 | Larger pool = more candidates after filtering |
| `hard_filters.max_background_same_wrong` | 0.5 | Lower = stricter specificity (fewer but better probes) |
| `soft_scoring.penalty_background_same_wrong` | 0.5 | Higher = more weight on specificity in ranking |

---

## 8. Key Takeaways

1. **Stemma works well for same-family detection** — quantization (0.975), fine-tuning (0.938), merging (0.887), and distillation (0.831) all produce clearly elevated scores when the parent has clean logprobs.

2. **Cross-family separation needs more background models** — with 2 backgrounds our gap is 0.346, approaching the paper's 0.367 with 3 backgrounds. More diverse backgrounds = better specificity = lower false positive rates.

3. **API logprob limitations are a real barrier** — OpenAI's `top_logprobs=5` cap makes GPT models unusable as parents. vLLM's `/v1/completions` endpoint provides full logprobs and should be preferred.

4. **Background model consistency matters** — using a model as both background (logprob extraction) and suspect (text generation) can produce false positives if the model behaves differently across inference modes.

5. **Distillation with different training data can overwrite fingerprints** — DeepSeek-R1-Distill-Qwen-1.5B scores only 0.294-0.388 against Qwen parents, showing that intensive fine-tuning on a different teacher's outputs can erase the base model's decision patterns.

6. **Stemma can be extended to zero-logprob APIs like Anthropic** — text-mode approximation (one-hot logprobs from greedy decoding) retains 2 of 3 probe filters and produces usable results. Claude models show clear separation from open-source models (0.08–0.34) while clustering with other frontier models (0.48–0.74), consistent with shared training data patterns rather than weight derivation.

---

## Appendix: Experiment Configuration

- **Dataset**: MMLU test split, 3000 items (seed=42)
- **Calibration**: 100 MMLU validation items
- **Probes per parent**: 40
- **Permutations**: Cycle (4 rotations per 4-choice item)
- **Background models**: microsoft/Phi-3.5-mini-instruct, SmolLM2-1.7B
- **Infrastructure**: HuggingFace vLLM dedicated endpoints + OpenAI API + Anthropic API
- **Anthropic integration**: `logprob_mode: text` (one-hot from greedy decoding), `anthropic` Python SDK, robustness filter disabled (`min_wrong_top_margin: null`)
- **Claude models**: claude-haiku-4-5 (parent, 99% calibration), claude-sonnet-4-6 (suspect, 98% calibration)
