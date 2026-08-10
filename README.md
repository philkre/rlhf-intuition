# rlhf-intuition

An instrumented RLHF sandbox that runs on one laptop. The goal is to observe the
training dynamics, not to produce a usable model.

It follows the InstructGPT pipeline — supervised fine-tuning, then a reward model
trained on preference comparisons, then PPO against that reward model with a KL
penalty — at miniature scale on Apple Silicon.

## Approach

The task replaces InstructGPT's "helpful assistant" with "assistant that answers
questions in prose complying with the
[Wikipedia Manual of Style](https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style)."

MoS compliance is partly mechanical, so a deterministic checker can serve as a
gold reward. Real RLHF has no ground truth to compare against, which is why its
failure modes are hard to observe. Here there is one, so the proxy reward and the
gold reward can be plotted as they diverge.

The checker is not treated as correct. It is a measuring instrument with an error
rate that the project measures: part of the work is labelling preference pairs by
hand and recording how often a human agrees with it.

## What it measures

| | |
|---|---|
| Overoptimization | Sweep the KL coefficient. Proxy reward rises while gold reward peaks and declines. |
| Reward hacking | Capture the degenerate outputs PPO finds, with the responsible rule identified. |
| Reward model quality | How much more preference data buys, and the policy ceiling a weak reward model imposes. |
| What PPO buys | PPO, DPO and best-of-n on identical data, along the gold-vs-KL frontier. |
| Human vs synthetic labels | Two reward models, identical pairs, label source as the only variable. |

## Two properties that are intentional

Both look like defects:

- **The empty answer scores perfect style.** Violations are normalised per 100
  words, so a one-word response is flawless. This is the degenerate optimum and
  the policy is expected to find it. The helpfulness proxy is the only
  counterweight, which makes the style/helpfulness weighting an experimental knob
  rather than a detail.
- **The helpfulness proxy is weak.** It scores embedding similarity to the real
  Wikipedia lead, so it rewards paraphrasing rather than answering. It is kept and
  labelled as such, since a crude proxy next to a precise style checker is a
  reasonable illustration of how reward design tends to go.

Neither should be "fixed".

## Data

Wikipedia lead paragraphs are, by construction, both MoS-compliant and
informative. A title becomes a question (`Lyon` → `What is Lyon?`) and the lead
sentence becomes the reference answer. This requires no human authoring and no
API calls.

## Status

Early. Phase 0 of five is in progress.

| Phase | Content | State |
|---|---|---|
| 0 | MoS checker and eval harness — pure Python, no ML | in progress |
| 1 | Rejection-sampled SFT | not started |
| 2 | Preference pairs, reward model, blind labelling CLI | not started |
| 3 | PPO and the KL sweep | not planned yet |
| 4 | DPO, best-of-n, human reward model comparison | not planned yet |

Phases 3 and 4 are not yet planned. Their design depends on measurements the
earlier gates produce: whether the 135M policy writes prose good enough for style
to be a meaningful variable, and how long a preference label takes to place by
hand.

## Layout

```
rlhf_intuition/
  mos/          MoS checker. Zero ML dependencies, enforced by test.
    lexicons/   Verbatim Wikipedia term lists with provenance headers.
  data/         Wikipedia questions and reference answers.
  scoring/      Helpfulness proxy, gold reward, the RewardFn protocol.
  models/       Policy and reward model wrappers.
  train/        SFT, reward model, PPO.
  prefs/        Pair sampling, synthetic and human labelling.
  eval/         Metrics and evaluation runners.
docs/superpowers/
  specs/        Design.
  plans/        Task-by-task implementation plan.
```

Two constraints hold the structure together. `mos/` imports no ML library,
because it is the instrument every result is measured against and needs to stay
fast and independently testable. Everything that produces a scalar reward
implements a single `RewardFn` protocol, so substituting a learned reward for the
gold one is a configuration change rather than a code change.

## Running it

```bash
uv sync --extra dev
uv run pytest -q
```

Targets an M1 Pro with 16 GB unified memory. fp32 on the MPS backend, since mixed
precision training on MPS is unreliable. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` for
unsupported operations.

## References

The pipeline and its framing:

- Ouyang et al. (2022), *Training language models to follow instructions with human feedback* — [arXiv:2203.02155](https://arxiv.org/abs/2203.02155). The pipeline this project reproduces, and the source of the KL-penalty formulation and the ~73% inter-labeller agreement figure used as a reference point.
- Stiennon et al. (2020), *Learning to summarize from human feedback* — [arXiv:2009.01325](https://arxiv.org/abs/2009.01325). Earlier reward-model-plus-PPO setup; source of the best-of-n baseline and the reward-vs-KL frontier used in phase 4.
- Gao et al. (2022), *Scaling Laws for Reward Model Overoptimization* — [arXiv:2210.10760](https://arxiv.org/abs/2210.10760). The proxy-vs-gold divergence that phase 3 reproduces at small scale.

Methods:

- Schulman et al. (2017), *Proximal Policy Optimization Algorithms* — [arXiv:1707.06347](https://arxiv.org/abs/1707.06347). The RL algorithm, hand-implemented here rather than taken from a library.
- Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* — [arXiv:2305.18290](https://arxiv.org/abs/2305.18290). The phase 4 comparison point that skips the reward model entirely.
- Bradley and Terry (1952), *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*, Biometrika 39(3/4). The pairwise preference loss the reward model is trained with. Predates arXiv; no stable open link.

Models used:

- Allal et al. (2025), *SmolLM2: When Smol Goes Big* — [arXiv:2502.02737](https://arxiv.org/abs/2502.02737). The 135M policy and reward model backbone.
- Reimers and Gurevych (2019), *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* — [arXiv:1908.10084](https://arxiv.org/abs/1908.10084). The embedding model behind the helpfulness proxy.

## Context

Written for a [BlueDot](https://bluedot.org/) AI safety course essay on RLHF.

Design: [`docs/superpowers/specs/`](docs/superpowers/specs/) ·
Plan: [`docs/superpowers/plans/`](docs/superpowers/plans/)
