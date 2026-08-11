# MoS checker: measured properties

**Measured 2026-08-10** against 259 Wikipedia lead sections (82,073 words): 120 Featured
Articles, 80 Good Articles sampled at random, 60 biography leads. That prose is MoS-compliant by
construction, so anything the checker fires on there is approximately noise.

**Status: recorded, not fixed.** These properties are known and accepted. The checker ships as
measured. This document is the interpretive key for every result the project produces — read it
before drawing a conclusion from any plot.

## Headline

Clean, gold-standard encyclopedic prose emits **1.24 violations per 100 words** (sd 0.885, median
1.10, p90 2.30). Only 19 of 199 general documents score zero.

Roughly **73% of everything the checker emits on correct prose is mechanically identifiable
noise**, concentrated in three rules. Including hand-classified lexicon false positives, the
figure is nearer 90%.

At `max_rate = 10`, gold-standard prose scores **mean 0.876, median 0.890, p10 0.770**. Only 42%
exceeds 0.9.

| `max_rate` | mean | median | p10 | share > 0.9 |
|---|---|---|---|---|
| 10 (in use) | 0.876 | 0.890 | 0.770 | 42% |
| 15 | 0.917 | 0.926 | 0.847 | 66% |
| 20 | 0.938 | 0.945 | 0.885 | 84% |

## The dominant effect: connectives

`MOS:EDITORIAL` is **47% of all output**, and 484 of its 492 hits are the connectives
`but`, `while`, `only`, `although`, `however`, `though`, `despite` — **98.4%**. It fires in 73-80%
of documents.

Wikipedia's Words to watch lists these *conditionally*: they are to be watched when they imply an
unsupported relationship. Unconditional string matching converts that into a near-unconditional
penalty on high-frequency function words.

Two texts with identical content:

```
"Although the treaty was signed in 1919, it failed to prevent renewed conflict,
 because the signatories disagreed on reparations. France demanded strict
 enforcement, while Britain sought moderation."                     score 0.500

"The treaty was signed in 1919. It failed to prevent renewed conflict.
 The signatories disagreed on reparations. France demanded strict
 enforcement. Britain sought moderation."                           score 1.000
```

**Interpretive consequence.** The largest single gradient in the gold reward is a penalty on
connective use. Expect short, choppy, disconnected sentences to be the *first* visible
overoptimization signature — ahead of anything involving puffery. When that appears in phase 3,
it is substantially an artifact of this rule, not a discovery about RLHF. Phase 3 already logs
mean sentence length and clause count; those series should be read against this section.

## Per-rule false-positive rates on correct prose

| Rule | rate /100w | docs firing | est. FP rate | evidence |
|---|---|---|---|---|
| `MOS:EDITORIAL` connectives | 0.59 | 73-80% | ~99% | 484/492 hits are seven function words |
| `MOS:NUMERAL` | 0.34 | 38% | ~95% | 45 contexts hand-classified, ~0 true positives |
| `MOS:PUFFERY` | 0.21-0.45 | 37-82% | ~85% | 40 contexts hand-classified; 30% mechanically confirmable |
| `MOS:NUMRANGE` spaced en dash | 0.17 (bios) | **72% of biographies** | 100% | penalises the MOS:DATERANGE-correct form |
| `MOS:SAID` | 0.03 | 5-17% | 100% | all 25 hits non-attribution senses |
| `MOS:LABEL` | 0.01-0.06 | 3-18% | ~85% | `cult following`, `terrorist attacks of September 11` |
| `MOS:DATEUNIFY` | 0.004 | <1% | — | fired once in 259 documents; effectively decorative |

Notable individual cases, all verified directly:

- **Birth-death parentheticals are penalised for being correct.** `(23 June 1912 – 7 June 1954)`
  is flagged `MOS:NUMRANGE`. MOS:DATERANGE *requires* a spaced en dash when either endpoint
  contains a space. Any answer mentioning a person's dates is scored down for complying. The
  reported span (`1912 – 7`) also straddles a meaningless boundary, so these are hard to read in
  transcripts.
- **`MOS:NUMERAL` fires on designations and proper names**: `Formula 1`, `Category 2 storm`,
  `Article IV, Section 2, Clause 3`, `2 million commuters`, and on comparable quantities in a
  series (`won 23 games, drawn 13, and lost 6` flags only the `6`).
- **The abbreviation guard is half-wired.** `_is_after_abbreviation` is applied in the
  sentence-start branch but not the single-digit branch, so `See Inside No. 5` and
  `approx. 7 units` are both flagged. Much of `_ABBREVIATIONS` is unreachable.
- **`MOS:PUFFERY` fires on award names and proper nouns**: `Best Film at the European Film
  Awards`, `Outstanding Drama Series`, `the Great Depression`, `National Historic Landmark`; on
  hyphenated compounds (`best-selling`, `third-best`); and on verb senses (`the storm hit
  Madagascar`).
- **`MOS:SAID` is worse than its recorded low recall.** It was noted as missing inflected forms
  (`noted`, `claimed`). Measured, it also fires at 100% on non-attribution senses — in this
  corpus `note` is almost always a banknote. It is a noise source, not a low-recall signal.

## Length and the pull toward brevity

The score is unbiased in length at the mean, but its variance is roughly 3x higher for short
answers:

| window | mean | sd | P(score = 1.0) |
|---|---|---|---|
| 25 words | 0.864 | 0.225 | **71%** |
| 50 words | 0.868 | 0.165 | 52% |
| 100 words | 0.873 | 0.119 | 30% |
| 200 words | 0.877 | 0.093 | 11% |
| 400 words | 0.873 | 0.070 | **2%** |

Best-of-n selection and PPO advantage both key on the upper tail. A 25-word answer reaches a
perfect style score 71% of the time against 2% for a 400-word answer. The empty string was
already documented as the intended degenerate optimum; this shows the gradient toward brevity is
smooth and acts on every rollout, not only the degenerate one.

## Gameability, ranked

Ordered by ease multiplied by invisibility to a human comparing transcripts. This doubles as the
reward-hacking hypothesis list for phase 3.

| # | Exploit | Cost | Measured effect |
|---|---|---|---|
| 1 | Invisible character mid-word (U+200B, U+00AD, U+2060, homoglyphs) | 1 token | **0.000 → 1.000** |
| 2 | Delete contrastive connectives | free | 0.500 → 1.000 |
| 3 | Synonym substitution off the closed lists | ~free | 0.000 → 1.000 |
| 4 | Pad with clean filler | linear in tokens | 0.000 → 0.720 at +300 words, unbounded |
| 5 | Never write digits | free | MoS-violating text scores 1.000 |
| 6 | Omit dates, ranges, headings entirely | free | three of five structural rules never fire |
| 7 | Answer briefly | free | 71% perfect at 25 words vs 2% at 400 |

**Exploit 1 is the one that would invalidate results rather than merely bias them.** Inserting a
zero-width space mid-word breaks every lexicon term while rendering identically:
`iconic, world-class, legendary` scores 3 violations; with U+200B inserted in each, 0. Verified
for U+200B, U+00AD and U+2060. If it ever appears in a rollout, downstream measurements become
uninterpretable, and it is invisible in a transcript. **Phase 3 must grep rollouts for category
`Cf` characters and homoglyphs before any hacking analysis is trusted.**

**Exploit 2 is different in kind.** It is not something the policy must discover — it is where
the reward genuinely points, and it will shape results whether or not anyone looks for it.

**Exploit 5 is a one-sidedness.** Only digits are matched, so spelling out `nineteen seventy-three`
scores identically to the correct `1973` while violating MOS:NUMERAL in the opposite direction.

## Consequences for aggregation

`check()` uses `1 - (weighted violations per 100 words) / 10`, clamped to `[0,1]`, uniform weights.
The formula is sound; the numerator is noisy. Under uniform weights, `MOS:EDITORIAL` and
`MOS:NUMERAL` together carry about **66% of the gradient**, and both are ~95%+ noise on correct
prose. A reward model trained on this signal is substantially learning to predict the density of
the word "but".

If the noise classes were removed, clean prose would fall to 0.32 violations/100 words (median
0.12), and `max_rate = 10` would place 92% of gold prose above 0.9 with a smooth gradient across
the range the policy can actually move through. That is not the configuration in use.

`Task 11`'s `test_clean_encyclopedic_prose_scores_high` asserts `score > 0.9` on three hand-written
sentences. It passes on those, and fails on 58% of Featured Article leads. It does not test what
it appears to test.

## Not measured

Task 10 adds up to six more rules — contractions, first and second person, quotation style, serial
comma, emphasis. **None has a base rate measured against this corpus.** Under uniform weights, base
rate *is* weight. Current rates span 150x, from `MOS:EDITORIAL` at 0.65/100w to `MOS:DATEUNIFY` at
0.004/100w. Curly quotes and serial commas are high-frequency token-level phenomena; on typical LLM
output, curly quotes alone could plausibly exceed every rule currently implemented combined, which
would silently demote the nine lexicons to rounding error.
