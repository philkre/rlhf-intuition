# MoS rule sources

Verification record for the six rules the design spec marked unconfirmed.

**Method.** Read from the raw wikitext of
`https://en.wikipedia.org/w/index.php?title=Wikipedia:Manual_of_Style&action=raw` on 2026-08-10,
and every shortcut resolved through the MediaWiki API to confirm it points at a real page. Raw
wikitext was used because two earlier passes through a summarising fetch returned paraphrase with
mutually inconsistent anchors — `MOS:SECOND` and `MOS:PRONOUNS` for second person in two different
attempts, neither of which is the actual shortcut.

Anchors originally guessed from memory in the design spec turned out to be **right** for
`MOS:YOU`, `MOS:LQ` and `MOS:CURLY`, and **wrong** for first person (`MOS:FIRSTPERSON` does not
exist; it is `MOS:I` / `MOS:WE`).

## Confirmed and implemented

| Rule | Shortcut | Resolves to |
|---|---|---|
| Contractions | `MOS:CONTRACTIONS` | Wikipedia:Manual of Style/Abbreviations |
| Second person | `MOS:YOU` | Wikipedia:Manual of Style |
| First person | `MOS:I`, `MOS:WE` | Wikipedia:Manual of Style |
| Logical quotation | `MOS:LQ`, `MOS:LOGICAL`, `MOS:INOROUT` | Wikipedia:Manual of Style |
| Quotation characters | `MOS:CQ`, `MOS:CURLY`, `MOS:STRAIGHT` | Wikipedia:Manual of Style |
| Emphasis | `MOS:EMPHASIS` | Wikipedia:Manual of Style/Text formatting |

Verbatim guideline text, as quoted in `rlhf_intuition/mos/prose.py`:

- **Contractions** — "Avoid contractions, which have little place in formal writing. For example,
  write *do not* instead of *don't*. Use of *o'clock* is an exception."
- **Second person** — "Avoid addressing the reader using *you* or *your*, which sets an
  inappropriate tone."
- **First person** — "To maintain an objective and impersonal encyclopedic voice, an article
  should never refer to its editors or readers using *I*, *my*, *we*, *us*, *our*, or similar
  words."
- **Logical quotation** — "Include terminal punctuation within the quotation marks only if it was
  present in the original material, and otherwise place it after the closing quotation mark."
- **Quotation characters** — "Use \"straight\" quotation marks, not curly ones. (For single
  quotes: 'straight', not curly.)"
- **Emphasis** — "Italics are used for emphasis, rather than boldface or capitals."

## Excluded: serial comma

`MOS:SERIAL` / `MOS:OXFORD` exists and resolves, but **states no prescription**:

> Editors may use either convention so long as each article is internally consistent.

Both `ham, chips, and eggs` and `ham, chips and eggs` are given as acceptable. The design spec
listed a serial comma rule; any implementation flagging either form would penalise valid prose, so
none is implemented and none is in the gold score. A consistency-only variant would be possible in
principle but was not built.

## Measured base rates

On 20 Wikipedia lead sections (9,271 words), fetched via the API. That prose is MoS-compliant by
construction, so hits approximate the false-positive floor.

| Rule | hits | per 100 words | docs firing |
|---|---|---|---|
| `MOS:WE` | 2 | 0.022 | 1/20 |
| `MOS:LQ` | 3 | 0.032 | 3/20 |
| `MOS:CONTRACTIONS` | 0 | 0.000 | 0/20 |
| `MOS:YOU` | 0 | 0.000 | 0/20 |
| `MOS:CURLY` | 0 | 0.000 | 0/20 |
| `MOS:EMPHASIS` | 0 | 0.000 | 0/20 |

Combined **0.086 per 100 words — 7% of all violations**, against 1.057 for the nine lexicons and
0.183 for the five structural rules. These six are far quieter on compliant prose than the rules
already in the scored set, so admitting them does not disturb the existing weighting.

Note that near-zero rates here are expected and do not mean the rules are inert: Wikipedia text
contains no curly quotes or contractions *because the guideline forbids them*. On model output
these rules fire readily — a single LLM-style sentence produced hits for all six.

## Known false positives, recorded not fixed

- **Regnal numerals** were 3 of 5 original `MOS:WE` hits — `Constantine I`, `Theodosius I`,
  `Justinian I`. Now filtered by checking whether the token before a lone `I` is capitalised.
  Corpus rate fell from 0.054 to 0.022 per 100 words.
- **First person inside quoted material.** Both surviving `MOS:WE` hits are `we` within a
  quotation. The guideline exempts quoted material, and it also permits figurative uses such as
  "Only portions of *De re publica* have come down to us" — which this rule still flags. Detecting
  quotation scope is out of scope.
- **Logical quotation is a heuristic and cannot be otherwise.** Whether terminal punctuation
  belongs inside the quotation depends on the source text, which the checker never sees. Measured
  on the corpus: 1 true positive (`"father of computers,"`) against 2 false positives, both
  periods correctly ending a fully quoted sentence.
- **Possessive `'s` is excluded entirely** from the contraction rule. That loses `it's`, but
  possessives vastly outnumber it in encyclopedic prose and the alternative over-flags.

See [`mos-checker-calibration.md`](mos-checker-calibration.md) for the equivalent measurements on
the lexicon and structural rules, where the false-positive rates are far higher.
