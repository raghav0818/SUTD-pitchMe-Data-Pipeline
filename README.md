# Public speaking dataset pipeline

Builds a clip-level dataset for training (distilling) a small **"scorer" SLM** that
rates public-speaking delivery. Reads a list of YouTube URLs, transcribes them, cuts
them into clips, measures objective speaking features, and asks Claude for **five 1–5
scores** per clip — `pacing`, `fluency`, `vocal_delivery`, `clarity`, `overall`. The
scores are the only label (no generated feedback text), and the dataset is exported in
an instruction/chat format ready to fine-tune a small model that mimics Claude cheaply.

## 0. Start here

Open **`schema.md`** and check the scoring rubric before doing anything else. The whole
pipeline outputs whatever that file defines.

## 1. Setup

You need `ffmpeg` on your `PATH` (whisper + pydub both need it) and an Anthropic API
key for the `score` stage.

### Windows (PowerShell)

```powershell
# system dependency:
winget install Gyan.FFmpeg
#   alternative: choco install ffmpeg

pip install -r requirements.txt
$env:ANTHROPIC_API_KEY="sk-..."        # only needed for the 'score' stage
```

### macOS / Linux

```bash
# system dependency:
#   macOS:  brew install ffmpeg
#   ubuntu: sudo apt install ffmpeg

pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...        # only needed for the 'score' stage
```

## 2. Add your sources

Edit `sources.csv`. Keep **both** tiers — `good` (TED, Toastmasters) and `amateur`
(meetups, student demos) — or the model just learns "everything scores high."

## 3. Run the tests

Verify the pure logic (stdlib only, no third-party deps needed) before running anything:

```bash
python -m unittest test_logic
```

## 4. Run the pipeline

```bash
python build_dataset.py --stage all          # whole pipeline
# or one stage at a time:
python build_dataset.py --stage download
python build_dataset.py --stage transcribe
python build_dataset.py --stage segment
python build_dataset.py --stage features
python build_dataset.py --stage score
python build_dataset.py --stage assemble
python build_dataset.py --stage export
```

Stages run in this order: `download → transcribe → segment → features → score →
assemble → export`. Each stage is resumable — it skips work already done, so you can
stop and restart. The `score` stage requires `ANTHROPIC_API_KEY`.

## Output

```
data/out/sft_train.jsonl    <- training split, ready for SLM fine-tuning
data/out/sft_val.jsonl      <- validation split
data/out/sft_test.jsonl     <- test split
data/out/metadata.parquet   <- the full dataset (one row per clip)
data/out/metadata.csv       <- same thing, human-readable
data/clips/*.mp3            <- the audio clips
```

The `sft_*.jsonl` files are the fine-tuning deliverable: one chat example per line in
instruction format — a `system` message (the scorer prompt), a `user` message with
`FEATURES:` (the measured feature dict) + `TRANSCRIPT:` (the clip text), and an
`assistant` message containing only the scores JSON
(`{"pacing":N,"fluency":N,"vocal_delivery":N,"clarity":N,"overall":N}`). Only clips with
all five scores present are exported, and the split column keeps speakers leak-free
across train/val/test.

`metadata` columns: the features (`wpm`, `filler_count`, `pitch_std`, ...), the five
score labels (`score_pacing`, `score_fluency`, `score_vocal_delivery`, `score_clarity`,
`score_overall`), the deterministic rule scores `auto_pacing` / `auto_fluency` (for QA,
not a training target), `label_source`, and `split`.

## Config

Key settings in `config.yaml`:

- `features.core_fillers` — canonical disfluencies (`um`, `uh`, ...) that drive the
  fluency signal, and `features.discourse_markers` (`like`, `you know`, ...) tracked
  separately. (This replaces the old single `filler_words` list.)
- `segment.max_clips_per_source` — caps clips per talk so tiers stay balanced.
- `scoring.model` + `scoring.max_retries` — the Claude model used for scoring and how
  many times to retry on an API/parse error. (This section was renamed from `feedback`.)

## The scoring stage (`score`)

This asks Claude for the five 1–5 scores per clip and tags them
`label_source = llm_draft` — the training target for now. Deterministic rule scores
(`auto_pacing` / `auto_fluency`) are computed alongside for agreement checks. For a real
product, **have a human review a sample** and re-tag corrected rows as `human`, then
train on (or evaluate against) only the trusted rows.
