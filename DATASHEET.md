# Public-Speaking Delivery Scoring Dataset - v1

**Built:** 2026-06-22 - **Pipeline:** `src/build_dataset.py`

## What it is
A clip-level dataset for training/evaluating a model that **scores public-speaking
delivery**. Each row is a 30-60 second clip of a single speaker, with computed
speech features and four delivery scores (1-5).

## Size & composition
| | |
|---|---|
| Clips | **265** |
| Speakers | **17** |
| Tiers | **161 `good`** (TED, Toastmasters world champions, keynotes) / **104 `amateur`** (student, meetup, 3MT) |
| Clip length | median **34 s** (range 17-61 s) |
| Split (speaker-grouped, leak-free - no speaker in two splits) | **train 211 / val 27 / test 27** |

## Files (`data/out/`)
- `metadata.parquet` / `metadata.csv` - the dataset, one row per clip (features + labels + split)
- `sft_train.jsonl` / `sft_val.jsonl` / `sft_test.jsonl` - training-ready instruction format
  (system + user[features+transcript] + assistant[scores JSON]): 211 / 27 / 27 examples
- `clips/*.mp3` - the audio clips (optional to ship)

## Labels (each 1-5)
`pacing`, `vocal_delivery`, `clarity`, `overall`.
- Rubric grounded in validated frameworks: **NCA "The Competent Speaker"**, **Public
  Speaking Competence Rubric** (Schreiber, Paul & Shibley 2012), **3MT** criteria.
- `label_source = llm_draft` - scored by **Claude (claude-sonnet-4-6)** from each clip's
  transcript + measured features.

## Features (computed per clip)
`wpm`, `discourse_count` / `discourse_rate`, pause stats (`pause_count`, `mean_pause_s`,
`longest_pause_s`), `pitch_mean` / `pitch_std` / `pitch_cv`, `energy_mean` / `energy_std`,
plus an `auto_pacing` rule baseline.

## Score balance (`overall`)
`1:5  2:19  3:52  4:119  5:70` - full 1-5 range present; skews to 4 (expected, 61% polished
speakers). `pacing` is well spread (1:38 ... 5:77); `clarity` spans 1-5.

## Recommended next steps
- Human-review a sample of clips, re-tag as `human`, and measure agreement.
- Add more amateur / monotone speakers to balance `clarity` / `vocal_delivery`.
- Scale sources for more volume and speaker diversity.

## Reproduce
```
pip install -r requirements.txt   # + ffmpeg on PATH
# put ANTHROPIC_API_KEY in .env
python src/build_dataset.py --stage all
```
