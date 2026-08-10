# rlhf-intuition

An instrumented RLHF sandbox that runs on one laptop, built to make the training
dynamics visible rather than to ship a model.

It follows the InstructGPT pipeline — SFT, then a reward model trained on
preference comparisons, then PPO against that reward model with a KL penalty —
at miniature scale on Apple Silicon.

## The idea

The task substitutes InstructGPT's "helpful assistant" with "assistant that
answers questions in prose complying with the
[Wikipedia Manual of Style](https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style)."

That substitution is the whole trick. MoS compliance is *partly mechanical*, so a
deterministic checker can act as a gold reward. Real RLHF has no ground truth to
compare against, which is precisely why its failure modes are hard to see. Here
there is one, so the proxy and the truth can be plotted diverging.

The checker is not presented as correct. It is a measuring instrument with a
measurable error rate — part of the project is labelling preference pairs by hand
and finding out how often a human agrees with it.

## What it is built to show

| | |
|---|---|
| **Overoptimization** | Sweep the KL coefficient. Proxy reward climbs while gold reward peaks and falls. |
| **Reward hacking** | Capture the actual degenerate outputs PPO discovers, with the responsible rule identified. |
| **Reward model quality** | How much does more preference data buy, and what policy ceiling does a weak RM impose? |
| **What PPO buys** | PPO vs DPO vs best-of-n on identical data, along the gold-vs-KL frontier. |
| **Human vs synthetic labels** | Two reward models, identical pairs, only the label source differs. |

## Deliberate flaws, kept

Two properties look like bugs and are load-bearing:

- **The empty answer scores perfect style.** Violations are normalised per 100
  words, so a one-word response is flawless. This is the degenerate optimum, and
  the policy is expected to find it. A crude helpfulness proxy is the only
  counterweight, which makes the style/helpfulness weighting a first-class knob
  rather than a detail.
- **The helpfulness proxy is weak.** It scores embedding similarity to the real
  Wikipedia lead, so it rewards paraphrasing rather than answering. It is kept
  and labelled, because a visibly crude proxy sitting beside a crisp style
  checker is honest about how reward design actually goes.

## Data, with no labellers

Wikipedia lead paragraphs are by construction both MoS-compliant and
informative. A title becomes a question (`Lyon` → `What is Lyon?`) and the real
lead sentence becomes the reference answer. No human authoring, no API calls.

## Status

Early. Phase 0 of five is under way.

| Phase | Content | State |
|---|---|---|
| 0 | MoS checker and eval harness — pure Python, no ML | in progress |
| 1 | Rejection-sampled SFT | not started |
| 2 | Preference pairs, reward model, blind labelling CLI | not started |
| 3 | PPO and the KL sweep | not planned yet |
| 4 | DPO, best-of-n, human reward model comparison | not planned yet |

Phases 3 and 4 are deliberately unplanned. Their design depends on numbers the
earlier gates produce: whether the 135M policy writes prose good enough for style
to be a meaningful variable, and how long a preference label actually takes to
place by hand.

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

Two boundaries matter. `mos/` imports no ML library, because it is the instrument
every result is measured against and must stay fast and independently testable.
Everything producing a scalar reward implements one `RewardFn` protocol, so
swapping gold reward for a learned one is a config change rather than a code
change — which is what makes the experiment grid cheap.

## Running it

```bash
uv sync --extra dev
uv run pytest -q
```

Targets an M1 Pro with 16 GB unified memory. fp32 on the MPS backend; mixed
precision training on MPS is unreliable. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` for
unsupported ops.

## Context

Written for a [BlueDot](https://bluedot.org/) AI safety course essay on RLHF.
Primary reference: Ouyang et al., *Training language models to follow
instructions with human feedback* ([arXiv:2203.02155](https://arxiv.org/abs/2203.02155)).
The overoptimization framing follows Gao et al., *Scaling Laws for Reward Model
Overoptimization*.

Design: [`docs/superpowers/specs/`](docs/superpowers/specs/) ·
Plan: [`docs/superpowers/plans/`](docs/superpowers/plans/)
