# Label schema — public speaking feedback + scoring

**This is step one. Read it, edit it, then run the pipeline.** Everything the code
produces is shaped by what's written here. Changing the score dimensions or the
feedback format later means re-labeling, so settle it now.

---

## Unit of data

One **clip** = 30–60 seconds of a single speaker. (Full talks are too long to be a
useful training example. The pipeline cuts them on pause boundaries.)

## What each clip row contains

### Inputs (computed automatically — these are also features the model can read)

| field | meaning |
|---|---|
| `clip_id` | stable id, traces back to source |
| `source_url`, `speaker_id`, `tier` | provenance; tier = `good` or `amateur` |
| `duration_s` | clip length |
| `text` | transcript |
| `wpm` | words per minute |
| `filler_count`, `filler_rate` | count + per-100-words rate of "um", "uh", etc. |
| `pause_count`, `mean_pause_s`, `longest_pause_s` | silence between words |
| `pitch_mean`, `pitch_std` | low `pitch_std` ≈ monotone |
| `energy_mean`, `energy_std` | loudness + its variation |

### Labels (what the model learns to OUTPUT)

**Scores — each 1 to 5:**

| dimension | what it measures |
|---|---|
| `pacing` | speed and rhythm |
| `fluency` | filler words, false starts, smoothness |
| `vocal_delivery` | energy + intonation (vs. flat/monotone) |
| `clarity` | articulation, how easy to follow |
| `overall` | holistic impression |

**Feedback:** 2–4 sentences of specific, actionable coaching, grounded in the actual
numbers ("you said 'um' 8 times — try a short silence instead").

### Label provenance (don't skip this)

Every labeled row carries `label_source` ∈ `{auto, llm_draft, human}`. You will want
to filter on this later — e.g. train only on human-reviewed rows, or measure how far
`llm_draft` drifts from `human`. Cheap to record now, painful to reconstruct later.

---

## Scoring rubric (starting anchors — calibrate after you see real clips)

**pacing**
- 5 = 130–160 WPM, varied rhythm
- 4 = 120–130 or 160–175
- 3 = 110–120 or 175–190
- 2 = 100–110 or 190–210
- 1 = under 100 or over 210

**fluency** (per 100 words)
- 5 = under 5 fillers
- 3 = 5 to 10 fillers
- 1 = over 10 fillers, frequent restarts

**vocal_delivery** — judge from `pitch_std` / `energy_std` + the audio
- 5 = expressive variation, emphasis lands
- 3 = some variation, mostly even
- 1 = flat / monotone

**clarity** — from transcript coherence + articulation
- 5 = easy to follow, clean sentences
- 1 = hard to parse, mumbling, broken grammar

**overall** — your holistic call, not just the average.

---

## Notes / known gaps

- **Bigram fillers** ("you know", "I mean", "sort of") are not caught by the simple
  single-token counter. Add a phrase pass in `stage_features` if you need them.
- **Structure** (intro/body/close, argument flow) can't be judged from a 30s clip.
  If you want it, score it at the *talk* level separately, not per clip.
- Keep both `good` and `amateur` tiers in your sources, or the model learns
  "everything is a 4" and is useless. The tier is itself a weak prior on the scores.
