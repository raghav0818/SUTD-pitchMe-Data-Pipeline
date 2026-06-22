# Label schema — public-speaking delivery (scores only)

**This is step one. Read it, edit it, then run the pipeline.** Everything the code
produces is shaped by what's written here. Changing the score dimensions or the
rubric anchors later means re-labeling, so settle it now.

This dataset is **scores-only**: every labeled clip carries five integer scores
(1–5) and nothing else. There is no generated feedback text — the scores are the
training target for a small "scorer" SLM that mimics Claude's judgement.

---

## Unit of data

One **clip** = 30–60 seconds of a single speaker. (Full talks are too long to be a
useful training example. The pipeline cuts them on pause boundaries.) We assume one
speaker per video — see "speaker diarization" under known gaps.

## What each clip row contains

### Inputs (computed automatically — these are also features the model can read)

| field | meaning |
|---|---|
| `clip_id` | stable id, traces back to source |
| `source_url` | URL of the source video |
| `speaker_id` | consistent per person; used to group the train/val/test split |
| `tier` | `good` or `amateur` (a weak prior on the scores) |
| `category` | talk category carried through from the source row |
| `license` | source license carried through from the source row |
| `duration_s` | clip length |
| `text` | transcript |
| `wpm` | words per minute |
| `filler_count`, `filler_rate` | count + per-100-words rate of **core fillers only** (um/uh/er/ah, etc.) — drives `fluency` |
| `discourse_count`, `discourse_rate` | count + per-100-words rate of discourse markers ("like", "you know", "I mean", "sort of", …) — tracked separately, **NOT** the primary fluency signal |
| `pause_count`, `mean_pause_s`, `longest_pause_s` | silence between words |
| `pitch_mean`, `pitch_std`, `pitch_cv` | `pitch_cv = pitch_std / pitch_mean` (normalized) — low `pitch_cv` ≈ monotone |
| `energy_mean`, `energy_std` | loudness + its variation |
| `auto_pacing`, `auto_fluency` | deterministic rule-based scores for QA/agreement only — **not** the training target |

Core fillers and discourse markers are deliberately split: only the **core**
disfluencies (um/uh/er/ah) feed `fluency`. Discourse markers are habits of speech
that don't necessarily signal disfluency, so they are measured but kept out of the
fluency score.

### Labels (what the model learns to OUTPUT)

**Five scores — each an integer 1 to 5. That is the entire label.**

| dimension | what it measures |
|---|---|
| `pacing` | speed and rhythm |
| `fluency` | core filler words / smoothness (um/uh/er/ah) |
| `vocal_delivery` | intonation + energy variation (vs. flat/monotone) |
| `clarity` | articulation, how easy to follow |
| `overall` | holistic impression |

There is **no feedback label.** This dataset trains a scorer, not a coach.

### Label provenance (don't skip this)

Every labeled row carries `label_source` ∈ `{auto, llm_draft, human}`. You will want
to filter on this later — e.g. train only on human-reviewed rows, or measure how far
`llm_draft` drifts from `human`. Cheap to record now, painful to reconstruct later.

- `llm_draft` — Claude scores all 5 dimensions. This is the training target for now.
- `auto` — deterministic rule scores for `pacing` & `fluency` only, stored as the
  `auto_pacing` / `auto_fluency` columns for QA / agreement checks (NOT the training
  target).
- `human` — reserved for later human review (no review UI this phase).

---

## Benchmark provenance

The five dimensions are not invented here — each maps onto a validated
public-speaking rubric. We score **only delivery dimensions that are observable in a
30–60s slice.** Content and structure dimensions (thesis, supporting material,
argument flow, intro/body/conclusion) are **intentionally excluded**: they cannot be
judged from a single clip, because the clip is a fragment of a larger talk and
carries no information about how the whole argument is built.

| dimension | grounded in | calibrated anchor |
|---|---|---|
| `pacing` | NCA "The Competent Speaker" C6 (rate); 3MT "steady pace" | TED avg ≈ 163 WPM; presentations ideal ~130–160; technical ~110–130. 5 = 130–165 WPM, degrade outward. |
| `fluency` | disfluency research / norms | ~6 fillers per 100 words is normal *conversation*; top speakers ≈ 0. Count **core** disfluencies only (um/uh/er/ah); discourse markers tracked separately. |
| `vocal_delivery` | NCA C6 (pitch/intensity); PSCR vocal expression | low pitch variation = monotone. Judge from **normalized** pitch `pitch_cv = pitch_std / pitch_mean`, not raw-Hz cutoffs. |
| `clarity` | NCA C7 (pronunciation/grammar/articulation); PSCR language | transcript coherence + articulation. |
| `overall` | 3MT / PSCR holistic | holistic judgement, NOT the mean of the others. |

**Citations**

- **PSCR** — Schreiber, Paul & Shibley, "The Development and Test of the Public
  Speaking Competence Rubric," *Communication Education* 61(3), 2012.
- **NCA** — "The Competent Speaker" Speech Evaluation Form, National Communication
  Association, 1990.
- **3MT** — Three Minute Thesis judging criteria, University of Queensland.
- **Disfluency norms** — *Advances in Physiology Education*, 2022; Toastmasters
  guidance on filler-word rates.
- **Vocal variety / F0 SD** — "Estimating Presentation Competence using Multimodal
  Nonverbal Behavioral Cues," arXiv:2105.02636.

---

## Scoring rubric (calibrated anchors)

**pacing** — from `wpm`. Ideal band is varied rhythm around the center; degrade
symmetrically as rate moves toward too-slow or too-fast.
- 5 = 130–165 WPM (varied rhythm)
- 4 = 120–130 or 165–180 WPM
- 3 = 110–120 or 180–195 WPM
- 2 = 100–110 or 195–210 WPM
- 1 = under 100 or over 210 WPM

**fluency** — from `filler_rate`, counting **core fillers only** (um/uh/er/ah) per
100 words. Conversational baseline is ~6 per 100 words; top speakers sit near 0.
- 5 = under 1 per 100 words
- 4 = under 2 per 100 words
- 3 = under 4 per 100 words
- 2 = under 6 per 100 words
- 1 = 6 or more per 100 words

**vocal_delivery** — judge from **normalized** pitch variation
`pitch_cv = pitch_std / pitch_mean` (plus `energy_std`). Normalization matters
because absolute pitch (F0) varies a lot by speaker and sex — a raw-Hz cutoff would
penalize low-voiced speakers and reward high-voiced ones for the same expressiveness.
Dividing by the mean makes the variation comparable across speakers. Low `pitch_cv`
= monotone.
- 5 = expressive variation, emphasis lands
- 3 = some variation, mostly even
- 1 = flat / monotone

**clarity** — from transcript coherence + articulation.
- 5 = easy to follow, clean sentences
- 1 = hard to parse, mumbling, broken grammar

**overall** — your holistic call. **NOT** the average of the other four.

---

## Notes / known gaps

- **Bigram discourse markers** ("you know", "I mean", "sort of") are now partially
  handled — the feature extractor matches multi-word entries as consecutive tokens,
  so they land in `discourse_count` / `discourse_rate`. Coverage is still limited to
  the configured marker list.
- **Talk-level structure** (intro/body/close, argument flow) still cannot be scored
  per clip — a 30–60s fragment carries no information about how the whole talk is
  built. If you want it, score it at the *talk* level separately, not per clip.
- **Pitch normalization is imperfect.** `pitch_cv` makes pitch variation more
  comparable across speakers, but it is still affected by recording quality, noise,
  and F0-extraction errors. Treat `vocal_delivery` as the noisiest of the five.
- **Speaker diarization is NOT done.** The pipeline assumes a single speaker per
  video. For multi-speaker amateur clips (panels, Q&A, interruptions) this is wrong
  and the features mix speakers — flag and check those sources manually.
- **Keep both `good` and `amateur` tiers** in your sources, or the model learns
  "everything is a 4" and is useless. The tier is itself a weak prior on the scores.
