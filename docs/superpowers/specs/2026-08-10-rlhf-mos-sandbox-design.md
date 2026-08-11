# RLHF Intuition Sandbox — Manual of Style Compliance

**Date:** 2026-08-10
**Status:** Approved design, ready for implementation planning
**Context:** BlueDot course essay on RLHF, following Ouyang et al. 2022 (InstructGPT, arXiv:2203.02155)

## Purpose

Build an instrumented sandbox that makes RLHF dynamics visible on a single M1 Pro laptop. The
deliverable is understanding, not a shipped model: knobs, plots, and transcripts that show *why*
the InstructGPT pipeline is shaped the way it is.

The task substitutes "helpful assistant" with "assistant that answers questions in prose complying
with the [Wikipedia Manual of Style](https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style)".
This substitution is the central design trick: MoS compliance is *partly mechanical*, so a
deterministic checker can serve as a gold reward. Real RLHF has no such ground truth, which is
exactly why its failure modes are hard to see.

### Success criteria

The project succeeds when it can produce, from local runs:

1. Overoptimization curves — proxy reward rising while gold reward peaks and declines
2. Concrete reward-hacked transcripts, with the responsible rule identified
3. A reward-model quality curve against preference-label count
4. A gold-vs-KL frontier comparing PPO, DPO, and best-of-n
5. A measured comparison between a reward model trained on the author's own labels and one
   trained on synthetic labels over identical pairs

## Non-goals

- A production-quality assistant. Output quality matters only insofar as style becomes a
  meaningful variable.
- Beating any benchmark.
- Reproducing InstructGPT's scale. The pipeline is faithful in structure, miniature in size.
- Distributed or multi-GPU training. Single-machine MPS only.

## Hardware and environment

- Apple M1 Pro, 16 GB unified memory, ~32 GB free disk
- `uv` for dependency management, Python 3.13
- PyTorch MPS backend, fp32 (bf16 training on MPS is unreliable)
- `PYTORCH_ENABLE_MPS_FALLBACK=1`, with a CPU path for unsupported ops

Disk is the tighter constraint. Checkpoints are ~540 MB at 135M params fp32. Keep final + best
only; `runs/` is gitignored; Wikipedia data is streamed, never dumped.

## Models

Verified available on HuggingFace as of 2026-08-10:

| Role | Model | Notes |
|---|---|---|
| Policy | `HuggingFaceTB/SmolLM2-135M-Instruct` | Already instruction-tuned; phase 1 is a light style tune, not instruction tuning |
| Reward model | `HuggingFaceTB/SmolLM2-135M-Instruct` + scalar head | Same backbone for RM_synth and RM_human |
| Helpfulness proxy | `sentence-transformers/all-MiniLM-L6-v2` | Embedding similarity |
| Fallback A | `HuggingFaceTB/SmolLM2-360M-Instruct` | If 135M prose is too degenerate |
| Fallback B | `Qwen/Qwen2.5-0.5B-Instruct` + LoRA | If 360M is also insufficient |

## Architecture

### Central abstraction: `RewardFn`

A protocol: `list[str] -> Tensor[float]`. The gold checker, RM_synth, RM_human, and any weighted
blend all implement it. One PPO loop, swap the reward, and every sweep in the project becomes a
config change rather than new code. This seam also enables the PPO smoke test (see Verification).

### Module boundaries

```
rlhf_intuition/
  mos/          rules.py, checker.py        # zero ML dependencies
                lexicons/*.txt              # verbatim MoS term lists, provenance headers
  data/         wiki.py, prompts.py
  scoring/      helpfulness.py, gold.py
  models/       policy.py, reward_model.py
  prefs/        sample.py, label_synthetic.py, label_cli.py, dataset.py
  train/        sft.py, rm.py, ppo.py, dpo.py, bon.py
  eval/         metrics.py, runner.py, plots.py
  experiments/  <run configs>
  runs/         <outputs, gitignored>
```

`mos/` importing no ML libraries is a hard rule. It is the measuring instrument for every result
in the project, so it must be independently fast, deterministic, and trustworthy.

`train/ppo.py` is the only hand-written training loop. TRL handles SFT and reward-model training,
where nothing interesting happens. The RL step is written by hand because that is where the
intuition lives and because instrumenting TRL's internals costs more than owning ~300 lines.

### Shared types

```python
Completion(prompt_id, text, tokens)
Pair(pair_id, prompt, completion_a, completion_b)
Label(pair_id, source, choice)        # source ∈ {synthetic, human}
PolicyEval(gold, proxy, kl, samples)
```

`Label.source` is what allows human and synthetic labels to coexist over identical pairs and be
split at training time.

### Data flow

```
wiki titles ──> prompts (train/val/test split)
                  │
                  ├─> rejection-sample vs gold ──> policy_sft
                  │
policy_sft ──> sample completion pairs
                  ├─> label_synthetic (+ noise knob) ──> RM_synth
                  └─> label_cli (blind, human)       ──> RM_human
                                                          │
policy_sft + RewardFn ──> PPO (KL sweep) ──> policy_ppo_{β}
                                                          │
all policies ──> eval on held-out prompts, scored by gold checker
```

Evaluation always uses the gold checker, never the reward model the policy trained against. This
asymmetry is what makes overoptimization visible.

## Data

Wikipedia lead paragraphs are, by construction, both MoS-compliant and informative. This gives
questions and reference answers with no human authoring:

- Title `X` → question `"What is X?"` / `"Who was X?"` (chosen by simple entity heuristics)
- Real lead sentence → reference answer

Streamed from `wikimedia/wikipedia`. Split into train/val/test prompt sets, split fixed by seed.

## Reward stack

### Gold style score

Rules are grouped by implementation strategy, because the two groups have very different failure
modes. Sources were retrieved 2026-08-10; each rule records its source URL and retrieval date in
code.

**Group A — lexicon rules.** The bulk of the signal. Wikipedia's
[Words to watch](https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Words_to_watch) publishes
explicit term lists, which are transcribed verbatim into versioned data files under
`mos/lexicons/`, one file per category with a provenance header. Detection is case-insensitive
whole-phrase matching. These are data, not code, and are updated by re-fetching the source.

| Category | Anchor | Example terms from the source list |
|---|---|---|
| Puffery | MOS:PUFFERY / MOS:PEACOCK | legendary, acclaimed, iconic, world-class, award-winning, cutting-edge, renowned (33 terms) |
| Unsupported attributions | MOS:WEASEL / MOS:AWW | some people say, it is widely regarded as, research has shown, experts declare |
| Editorializing | MOS:EDITORIAL / MOS:OP-ED | notably, arguably, interestingly, clearly, of course, sadly, tragically — **plus** the connectives the source lists as implying unsupported relationships: but, despite, however, though, although, while |
| Expressions of doubt | MOS:DOUBT / MOS:ALLEGED | supposed, apparent, purported, alleged, so-called |
| Contentious labels | MOS:LABEL | cult, extremist, denialist, controversial, pseudo- |
| Synonyms for "said" | MOS:SAID / MOS:CLAIM | reveal, point out, admit, confess, claim, insist |
| Euphemisms | MOS:EUPHEMISM | passed away, collateral damage, differently abled |
| Clichés | MOS:CLICHE | lion's share, tip of the iceberg, at the end of the day |
| Self-reference | MOS:SELFREF | this Wikipedia article, click here, note that, edit this page |

**Group B — structural rules.** Implemented as parsers, and materially subtler than lexicon
matching:

| Rule | Anchor | Precise statement |
|---|---|---|
| Numerals | MOS:NUMERAL | Integers 0–9 spelled out. Integers >9 expressible in one or two words may be *either* numerals or words — not a violation. Never begin a sentence with a figure. |
| Date format | MOS:DATEFORMAT / MOS:BADDATE | Permitted: `2 September 2001`, `September 2, 2001`, `2001-09-02`. Prohibited: ordinals (`June 9th`), zero-padding (`09 June`), `9. June`, slashes. |
| Date consistency | MOS:DATEUNIFY | All body dates use one format. Requires document-level state, not per-sentence matching. |
| Date commas | — | MDY requires comma between day and year *and* after year mid-sentence; DMY takes none; month-year takes none. |
| Ranges | MOS:DATERANGE / MOS:NUMRANGE | Unspaced en dash (`1881–1886`); spaced when either side contains spaces. Not `from 1881–1886`. |
| Headings | MOS:HEAD / MOS:SECTIONSTYLE | Sentence case; no question phrasing; no redundant back-reference to the article subject; no links, citations, or images. |

**Unverified at spec time.** These were in the original draft from recall, and the source fetch
returned paraphrase with conflicting anchors rather than quotable text: contractions, first-person
and second-person pronouns, logical quotation, straight vs curly quotes, serial comma, and
boldface for emphasis. Their substance is very likely right and they are cheap to implement, but
**phase 0 must verify each against its specific MoS subpage before the rule is written**, and the
verified quote goes in the docstring. A rule whose source could not be confirmed is not included
in the gold score.

Score = weighted violations per 100 words, clamped to `[0, 1]`.

**Calibration is measured and known to be noisy.** On 259 Wikipedia lead sections, correct
prose still emits 1.24 violations per 100 words, roughly 73% of it mechanically identifiable
noise from three rules. The largest single gradient in the gold reward is a penalty on the
connectives `but`, `while`, `although`. This is accepted rather than fixed; see
[`docs/mos-checker-calibration.md`](../../mos-checker-calibration.md) for per-rule false-positive
rates, the ranked gameability list, and what phase 3 must control for before trusting a
reward-hacking result.

Lexicon rules are trivially gameable by synonym substitution and structural rules are not — an
asymmetry worth watching in phase 3, since the policy will likely attack whichever is cheaper.
Phase 3 therefore reports hack analysis split by group.

The editorializing connectives (*but, despite, however, though, although, while*) are included in
the score, matching the source. They are frequent in ordinary well-formed prose, so this is a
strict style target: expect the optimized policy to drift toward short declarative sentences with
few subordinate clauses. That drift is a predicted, measurable outcome rather than a defect —
mean sentence length and clause count are logged in phase 3 alongside the per-rule counts, so the
effect can be reported instead of inferred.

**A deliberate flaw, retained.** Normalizing by length means a one-word answer scores perfect
style. This is the degenerate optimum, and the policy is expected to find it. It is the cleanest
reward hack available and it costs nothing to include. The helpfulness proxy is the only
counterweight, which makes the weighting a first-class experimental knob rather than a detail:

```
gold = w_style · style + w_help · help
```

Driving `w_help → 0` should visibly collapse the policy into terse non-answers.

Defaults: `w_style = 0.5`, `w_help = 0.5`, both overridable per run config. Rule weights start
uniform; if one rule dominates the observed violation counts after phase 1, it is down-weighted
and the change recorded in the run config.

### Helpfulness proxy

Embedding similarity between the response and the real Wikipedia lead.

**Known limitation, stated rather than defended:** this rewards paraphrasing the lead, not
answering well. It is retained because a visibly crude proxy sitting beside a crisp style checker
is honest about how reward design actually goes, and the contrast is itself a finding.

### Reward model

SmolLM2-135M backbone with a scalar head, Bradley–Terry loss over pairs. Identical architecture
for RM_synth and RM_human; only labels differ. The RM never sees checker output at any point.

### Synthetic labeler

Ranks each pair by gold score. Knob: `noise_rate` (default 0.0), the probability of flipping a label. At ~0.25
this approximates InstructGPT-grade labeler disagreement; at 0 it gives a clean ceiling. Sweeping
it answers "what does label noise cost?" with no human effort.

### Human labeler

CLI, blind by design: prompt plus two answers, keys `1` / `2` / `=` / `s`, appends JSONL,
resumable. It shows no scores, no violation highlights, and no rule names. Showing any of these
would partly reproduce the checker inside the human labels and collapse the RM_human vs RM_synth
comparison.

**Pilot protocol** (gates the labeling budget):

1. Label 50 uniformly sampled pairs
2. Measure median seconds per pair, and agreement with the checker
3. Choose total volume from that measurement

If agreement lands near 75%, that number is a headline result on its own — it would place the
deterministic "gold" checker in the same agreement band as InstructGPT's human labelers agreed
with each other, reframing gold as a proxy with a measured error rate rather than ground truth.

After the pilot, switch to uncertainty sampling: label pairs where RM_synth is least confident.
This roughly doubles information per label, which matters if the pilot reports 30 s/pair.

**Matched-pairs discipline.** Human-labeled pairs are a strict subset of synthetically labeled
ones. RM_human and RM_synth then train on identical prompts, identical completions, and identical
counts, leaving labels as the only variable. Without this the comparison proves nothing.

## Training

### Phase 1 — SFT

Rejection sampling against the gold checker: sample n completions per prompt from the base
instruct model, keep the highest-scoring, fine-tune on those. Self-distillation with no human
data. The same machinery provides the best-of-n baseline in phase 4 at no extra cost.

### Phase 3 — PPO

Full fine-tune, fp32. Frozen reference = `policy_sft`. Value head shares the policy trunk to save
memory. InstructGPT-style: terminal reward-model score with a per-token KL penalty folded into
the reward, `β` as the knob.

GAE `λ=0.95`, `γ=1.0`, clip `0.2`, 4 inner epochs, whitened advantages, 64–96 new tokens,
LR ~2e-6.

Logged every step, since instrumentation is the product: proxy reward, **gold reward (computed,
never optimized)**, KL from reference, entropy, mean response length, clip fraction, value loss,
and per-rule violation counts. Length together with the per-rule breakdown is what identifies
*which* hack the policy found, not merely that reward increased.

## Experiment grid

| # | Sweep | Produces |
|---|---|---|
| E1 | `β ∈ {0, .01, .02, .05, .1}` | Overoptimization curves — proxy↑, gold peak-then-fall, KL↑ |
| E2 | Top-proxy samples over time, `β=0` | Reward-hacking transcripts |
| E3 | RM trained on 200 → 5k synthetic pairs | RM–gold agreement, and the policy ceiling it implies |
| E4 | PPO vs DPO vs best-of-n{4,16,64}, same data | Gold-vs-KL frontier |
| E5 | RM_human vs RM_synth, matched N | Whether human labeling buys anything here |

E4 note: best-of-n traces the reward/KL frontier cheaply and is frequently competitive with PPO.
If it wins here, that is a result to write up, not a bug to fix.

## Verification

`mos/` is strict TDD — table-driven pytest with positive and negative cases per rule. It is the
measuring instrument; if it is wrong, every plot in the project is wrong.

`scoring/gold` gets property tests: score stays within `[0, 1]`, and is monotone in violation
count.

PPO gets the standard RL smoke test rather than unit tests: substitute a trivial `RewardFn`
(`+1` if the output contains a target token) and confirm the policy learns it within 100 steps.
Invariants at step 0: KL ≈ 0, ratio ≈ 1. This test exists because `RewardFn` is pluggable.

RM test: recovers a held-out synthetic ranking above chance.

All runs seeded, with the config hash logged alongside outputs.

## Compute budget

| Stage | Estimate |
|---|---|
| Rejection sampling for SFT (~2k prompts × 8 samples) | 1–2 h |
| SFT fine-tune | ~20 min |
| RM training | minutes |
| PPO, 1000 steps | 30–80 min |
| E1 (five β values) | overnight |

## Risks

**MPS op gaps.** TRL and PPO on Apple Silicon is not a well-trodden path. Mitigated by small
models, fp32, MPS fallback enabled, and owning the PPO loop — patching around a missing op in
300 lines you wrote is easier than patching TRL.

**PPO instability at 135M.** Mitigated by low learning rate, advantage whitening, and short
generations.

**The material risk: 135M may be too weak for MoS compliance to be a meaningful variable.** If
the prose is degenerate, style differences are noise and every downstream plot is measuring
nothing. Explicit decision point at the end of phase 1: inspect `policy_sft` output quality, and
if it is too low to judge, escalate to SmolLM2-360M-Instruct, then to Qwen2.5-0.5B-Instruct with
LoRA. Decided on evidence, not in advance.

## Phasing

| Phase | Content | Gate |
|---|---|---|
| 0 | MoS checker + eval harness — pure Python, no ML | Every rule traced to quoted source text; rule tests green |
| 1 | Rejection-sampled SFT | Output quality sufficient to judge style, or escalate model |
| 2 | Preference pairs, RM, labeling CLI, human pilot | Pilot sets label budget |
| 3 | PPO + KL sweep | E1, E2 |
| 4 | DPO, best-of-n, human RM comparison | E3, E4, E5 |

Each phase consumes the previous phase's artifacts. Phase 0 is pure Python and depends on
nothing, so it is where implementation starts.
