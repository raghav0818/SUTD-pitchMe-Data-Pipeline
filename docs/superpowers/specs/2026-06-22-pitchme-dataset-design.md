# Pitchme dataset maker — design spec (2026-06-22)

**Status:** approved. This is the single source of truth. Every file below conforms to the contracts here.

## Goal

Produce a **clip-level dataset for training a small "scorer" SLM** for public-speaking delivery.
Pilot scale: **~300–500 clips from ~18–20 talks, labeled today.** Datasets are the only deliverable
— **no model-training code in this phase.**

### Framing — distillation
Claude scores the pilot clips now; later, a small SLM is trained to *mimic Claude's scoring* cheaply/offline.
The SLM's input is **exactly what we feed Claude**: the transcript (primary signal) + the measured
features (auxiliary). Output: **five integer scores 1–5**. No generated feedback text.

### Scope
- **Unit:** one 30–60s clip of a single speaker (cut on pause boundaries — already implemented).
- **Dimensions (clip-level delivery only):** `pacing`, `fluency`, `vocal_delivery`, `clarity`, `overall`.
- **Out of scope (deliberate):** model training/inference, multimodal/audio-to-LLM, speaker diarization
  (noted as known gap — fine for single-speaker TED talks), human-review UI, Batch API.

## Benchmark grounding (use this for schema.md + the scoring rubric)

Our 5 dimensions map onto validated rubrics; content/structure items are intentionally excluded because
they can't be judged from a 30–60s clip.

| Dimension | Grounded in | Calibrated anchor |
|---|---|---|
| `pacing` | NCA "Competent Speaker" C6 (rate); 3MT "steady pace" | TED avg ≈163 WPM; presentations ideal 130–160; technical 110–130. 5 = 130–165 WPM, degrade outward. |
| `fluency` | disfluency research | ≤~1.3% of words (~5/min) still effective; ~6/100w is normal *conversation*; top speakers ≈0. **Count only core disfluencies (um/uh/er/ah) for fluency; discourse markers (like/actually/you know) are tracked separately and are NOT the primary fluency signal.** |
| `vocal_delivery` | NCA C6 (pitch/intensity); PSCR vocal expression | low pitch variation = monotone. Use **normalized** pitch (`pitch_cv = pitch_std/pitch_mean`), not raw-Hz cutoffs (F0 varies by speaker/sex). |
| `clarity` | NCA C7 (pronunciation/grammar/articulation); PSCR language | transcript coherence + articulation. |
| `overall` | 3MT / PSCR holistic | holistic judgement, NOT the mean of the others. |

**Citations** (put a short list in schema.md): PSCR — Schreiber, Paul & Shibley, *Communication Education* 61(3), 2012;
NCA "The Competent Speaker" Speech Evaluation Form (1990); 3MT judging criteria (UQ); disfluency norms —
*Advances in Physiology Education* 2022 / Toastmasters; vocal variety / F0 SD — "Estimating Presentation
Competence using Multimodal Nonverbal Behavioral Cues" (arXiv 2105.02636).

## Label provenance
Every labeled row carries `label_source ∈ {auto, llm_draft, human}`.
- `llm_draft` — Claude scores all 5 dims (the training target for now).
- `auto` — deterministic rule scores for `pacing` & `fluency` only, stored as `auto_pacing`/`auto_fluency`
  columns for QA/agreement checks (NOT the training target).
- `human` — reserved for later human review (no UI this phase).

---

## File-by-file contracts

### `config.yaml` (owner: lead)
```yaml
paths:
  root: ./data
  sources: ./sources.csv
whisper:
  model: base            # base | small | medium | large-v3
  language: en           # null = auto-detect
segment:
  clip_min_s: 30
  clip_max_s: 60
  max_clips_per_source: 25     # NEW — cap clips per talk to keep tiers balanced
features:
  core_fillers: [um, uh, er, ah, mm, hmm]        # canonical disfluencies -> drive fluency
  discourse_markers: [like, basically, actually, literally, so, "you know", "i mean", "sort of", "kind of"]
  pause_threshold_s: 0.5
scoring:                 # renamed from 'feedback'
  model: claude-sonnet-4-6        # or claude-haiku-4-5-20251001 for cheaper bulk
  max_retries: 3
split:
  ratios: [0.8, 0.1, 0.1]   # train / val / test
  seed: 13
```

### `build_dataset.py` (owner: lead)

**Pure helpers (stdlib-only, unit-tested in test_logic.py) — EXACT signatures:**

- `normalize(token) -> str` — lowercase, strip everything except word chars + apostrophe. (unchanged)
- `compute_text_features(words, duration_s, core_fillers, discourse_markers, pause_threshold=0.5) -> dict`
  - `words`: list of `{'word','start','end'}`.
  - returns keys: `n_words`, `wpm`, `filler_count`, `filler_rate` (core fillers per 100 words),
    `discourse_count`, `discourse_rate`, `pause_count`, `mean_pause_s`, `longest_pause_s`.
  - core fillers: single-token normalized match against `core_fillers`.
  - discourse markers: match **single tokens AND bigrams** — entries containing a space (e.g. "you know")
    match two consecutive normalized tokens.
  - rounding: wpm 1dp; rates 2dp; pauses 2dp.
- `chunk_words(words, lo, hi, pause_break=0.6) -> list[list[word]]` — greedy clip grouping. (unchanged)
- `speaker_grouped_split(rows, ratios=(0.8,0.1,0.1), seed=13) -> rows` — assigns `split`; all of one
  `speaker_id`'s clips land in the same split. (unchanged)
- `auto_pacing(wpm) -> int` — 5 if 130≤wpm≤165; 4 if 120≤wpm<130 or 165<wpm≤180; 3 if 110≤wpm<120 or
  180<wpm≤195; 2 if 100≤wpm<110 or 195<wpm≤210; else 1.
- `auto_fluency(filler_rate) -> int` — 5 if rate<1; 4 if rate<2; 3 if rate<4; 2 if rate<6; else 1.

**Stages:**
- `download` — per-row `try/except`: one bad URL logs `!! download failed` and is skipped, run continues.
- `transcribe` — per-file `try/except`, skip on failure.
- `segment` — respect `max_clips_per_source`; skip chunks with `< 5` words; **carry `category` and
  `license` through into clips_meta** (currently dropped).
- `features` — use new `compute_text_features` signature; add `pitch_cv = pitch_std/pitch_mean`
  (0.0 if pitch_mean==0). Keep `pitch_mean/std`, `energy_mean/std`.
- `score` (renamed from `feedback`) — ask Claude for JSON `{"pacing":1-5,"fluency":1-5,
  "vocal_delivery":1-5,"clarity":1-5,"overall":1-5}` only (no feedback). Validate each value is an int in
  1..5 (coerce; skip+log row if invalid). Retry up to `scoring.max_retries` on API/parse error.
  Also compute `auto_pacing`/`auto_fluency` from features. Write `labels.csv` columns:
  `clip_id, score_pacing, score_fluency, score_vocal_delivery, score_clarity, score_overall,
  auto_pacing, auto_fluency, label_source`. Checkpoint after every row (resumable).
- `assemble` — merge features+labels, run `speaker_grouped_split`, write `metadata.parquet` + `metadata.csv`.
- `export` (NEW, runs after assemble) — emit `data/out/sft_train.jsonl`, `sft_val.jsonl`, `sft_test.jsonl`
  using the `split` column. One JSON object per line:
  ```json
  {"messages":[
    {"role":"system","content":"<SCORER_SYSTEM_PROMPT>"},
    {"role":"user","content":"FEATURES:\n<compact json of the feature dict>\n\nTRANSCRIPT:\n<text>"},
    {"role":"assistant","content":"{\"pacing\":N,\"fluency\":N,\"vocal_delivery\":N,\"clarity\":N,\"overall\":N}"}
  ]}
  ```
  Only rows with all 5 `score_*` present are exported.

`STAGES`/`ORDER` updated to: `download, transcribe, segment, features, score, assemble, export`.

**Canonical scorer system prompt** (shared by `score` prompt grounding and the JSONL system message):
> "You are a public-speaking delivery scorer. Given a 30–60s clip's measured features and transcript,
> rate five dimensions from 1 (poor) to 5 (excellent): pacing, fluency, vocal_delivery, clarity, overall.
> Ground each score in the rubric and the measured numbers. Reply with ONLY a JSON object of the five
> integer scores."

### `test_logic.py` (owner: agent — stdlib `unittest` only, NO third-party imports)
Cover every pure helper with the exact signatures above:
- `normalize`: punctuation/case stripping, apostrophes kept.
- `compute_text_features`: wpm math; core-filler counting; **bigram** discourse matching ("you know");
  pause detection at threshold; empty-input edge cases (n_words=0 → no division error).
- `chunk_words`: respects lo/hi; cuts on pause ≥ pause_break; keeps a long-enough trailing chunk; drops a tiny one.
- `speaker_grouped_split`: no speaker split across train/test; ratios roughly honored; deterministic with seed.
- `auto_pacing` / `auto_fluency`: boundary values for every band.
Run with `python -m unittest test_logic` (must pass with zero third-party deps installed).

### `sources.csv` (owner: agent)
Columns: `url,speaker,category,license,quality_tier`. Replace ALL placeholder rows.
- ~18–20 **specific real video URLs** (not channel/playlist URLs — `stage_download` downloads each row's URL).
- Both tiers: `good` (TED/TEDx/Toastmasters finals/keynotes) and `amateur` (student/meetup/first-timer talks).
- `speaker`: consistent per person (used to group the split). For multi-speaker channels, use a unique
  per-video speaker key. Research current real URLs via web search; mark any you're unsure of so they can be
  verified (bad URLs now skip safely thanks to per-row error handling).
- Also document the robust `collect_sources.py` channel-expansion commands at the top of the file as comments.

### `README.md` (owner: agent)
Update to reflect: scores-only (no feedback), the new `score`/`export` stages, the `sft_*.jsonl` outputs,
and **Windows setup** (ffmpeg via `winget install Gyan.FFmpeg`; PowerShell `$env:ANTHROPIC_API_KEY="..."`
instead of `export`). Keep macOS/Linux notes too. Mention `python -m unittest` for tests.

### `.gitignore` (owner: lead)
Ignore `data/`, `__pycache__/`, `*.pyc`, `.venv/`, `venv/`, `.env`.

## Pilot run (after implementation)
```
pip install -r requirements.txt           # + ffmpeg on PATH
$env:ANTHROPIC_API_KEY="sk-..."            # PowerShell
python -m unittest test_logic              # verify pure logic
python build_dataset.py --stage all
# -> data/out/metadata.parquet + sft_{train,val,test}.jsonl
```
