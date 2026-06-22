# Public speaking dataset pipeline

Builds a clip-level dataset for a model that **scores** public speaking and **gives
feedback**. Reads a list of YouTube URLs, transcribes them, cuts them into clips,
measures objective speaking features, drafts scores + feedback, and assembles a
versioned dataset with a leak-free train/test split.

## 0. Start here

Open **`schema.md`** and decide your labels before doing anything else. The whole
pipeline outputs whatever that file defines.

## 1. Setup

```bash
# system dependency (whisper + pydub both need ffmpeg):
#   macOS:  brew install ffmpeg
#   ubuntu: sudo apt install ffmpeg

pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...        # only needed for the 'feedback' stage
```

## 2. Add your sources

Edit `sources.csv`. Keep **both** tiers — `good` (TED, Toastmasters) and `amateur`
(meetups, student demos) — or the model just learns "everything scores high."

## 3. Run

```bash
python build_dataset.py --stage all          # whole pipeline
# or one stage at a time:
python build_dataset.py --stage download
python build_dataset.py --stage transcribe
python build_dataset.py --stage segment
python build_dataset.py --stage features
python build_dataset.py --stage feedback
python build_dataset.py --stage assemble
```

Each stage is resumable — it skips work already done, so you can stop and restart.

## Output

```
data/out/metadata.parquet   <- the dataset (one row per clip)
data/out/metadata.csv       <- same thing, human-readable
data/clips/*.mp3            <- the audio clips
```

`metadata` columns: the features (`wpm`, `filler_count`, `pitch_std`, ...), the
labels (`score_pacing` ... `score_overall`, `feedback`), `label_source`, and `split`.

## The labeling stage (`feedback`)

This drafts scores + feedback with an LLM and tags them `label_source = llm_draft`.
For a real product, **have a human review a sample** and re-tag corrected rows as
`human` — then you can train on, or evaluate against, only the trusted rows. If you'd
rather not use an LLM at all, replace `stage_feedback` with a template or a human
labeling tool (Label Studio is free).
