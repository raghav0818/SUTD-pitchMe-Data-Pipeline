# Pitchme - Public Speaking Delivery Dataset

## What this project does

This project takes YouTube videos of people giving speeches and turns them into
training data for a small AI model that scores public speaking delivery.

The idea is simple: good public speaking coaches are expensive and slow. The goal
is to train a small, cheap AI model that can watch a short clip of someone speaking
and give it a score from 1 to 5 on four things — how fast they talk, how expressive
their voice is, how clear they are, and an overall impression. Once trained, that
model can score thousands of clips automatically without needing a human or a large
expensive AI every time.

---

## How the whole pipeline works, step by step

### Step 1 — You tell it which videos to use (`sources.csv`)

`sources.csv` is a simple spreadsheet where each row is one YouTube video. You give
it the URL, the speaker's name, and whether the speaker is "good" (TED talk,
Toastmasters champion, professional keynote) or "amateur" (student speech, meetup
talk, university 3MT competition).

You need both good and amateur speakers, otherwise the model only ever sees great
speakers and learns nothing about what bad delivery looks like.

To add a whole YouTube channel at once instead of copying URLs one by one, run:

```
python src/collect_sources.py "https://www.youtube.com/@TED/videos" --tier good --speaker-from-title --limit 40
```

### Step 2 — Download the audio (`--stage download`)

The pipeline downloads the audio from each YouTube URL using a tool called `yt-dlp`.
It saves the audio as an MP3 file. It does not download the video — just the sound,
which is all we need.

```
python src/build_dataset.py --stage download
```

### Step 3 — Transcribe the speech (`--stage transcribe`)

The pipeline uses a speech-to-text model called Whisper (made by OpenAI, runs
locally on your machine) to convert each audio file into a transcript — a written
record of every word spoken, including the exact time each word started and ended.

Those word timestamps are important. They let the pipeline detect pauses (gaps
between words) and measure how fast the speaker is talking.

```
python src/build_dataset.py --stage transcribe
```

### Step 4 — Cut into clips (`--stage segment`)

A full TED talk is 12-18 minutes long. That is too long to be a single training
example. The pipeline cuts each talk into short clips of 30-60 seconds by finding
natural pause points in the transcript — places where the speaker pauses between
sentences.

One 15-minute talk typically produces around 15-20 clips. Each clip is an
independent training example with its own audio file and its own section of the
transcript.

```
python src/build_dataset.py --stage segment
```

### Step 5 — Measure the speech features (`--stage features`)

For each clip, the pipeline automatically measures several things about how the
person is speaking:

| Feature | What it is |
|---|---|
| `wpm` | Words per minute — how fast they are talking |
| `pause_count` | How many times they pause mid-speech |
| `longest_pause_s` | The longest silence in the clip (in seconds) |
| `pitch_mean`, `pitch_std`, `pitch_cv` | The pitch of their voice and how much it varies. `pitch_cv` is normalized so it is fair to compare a deep male voice to a high female voice |
| `energy_mean`, `energy_std` | How loud they are and how much the loudness varies |
| `discourse_count`, `discourse_rate` | How often they use filler phrases like "you know", "I mean", "sort of", "like", "basically" |
| `auto_pacing` | A rule-based pacing score calculated directly from WPM — used as a quality check, not as a training label |

These numbers become the input features that the AI model reads when it scores a clip.

```
python src/build_dataset.py --stage features
```

### Step 6 — Score each clip using Claude (`--stage score`)

This is the most important step. The pipeline sends each clip's measured features
and transcript to Claude (an AI made by Anthropic) and asks it to score the clip on
four dimensions from 1 to 5.

Claude acts as the expert judge here. Later, a much smaller and cheaper model will
be trained to copy Claude's judgement — that is the whole point of building this
dataset. You pay for Claude once to label the data, and then the small model can
score new clips for almost nothing.

This step requires your Anthropic API key to be saved in a file called `.env` in
the project folder:

```
ANTHROPIC_API_KEY=sk-ant-...
```

```
python src/build_dataset.py --stage score
```

### Step 7 — Assemble and export (`--stage assemble` then `--stage export`)

The pipeline combines everything — the clip metadata, the measured features, and
the Claude scores — into the final output files in `data/out/`.

```
python src/build_dataset.py --stage assemble
python src/build_dataset.py --stage export
```

Or run all stages at once:

```
python src/build_dataset.py --stage all
```

---

## The four scoring dimensions

The scores are grounded in real public speaking research, not made up. Each
dimension maps onto a validated rubric used by communication researchers.

### Pacing (1-5)
How fast or slow the speaker talks, and whether the rhythm is natural.

Based on the NCA "Competent Speaker" rubric and 3MT judging criteria. The ideal
speed for presentations is roughly 130-165 words per minute — fast enough to sound
confident, slow enough to follow. The score degrades as you move away from that range.

| Score | WPM range |
|---|---|
| 5 | 130-165 WPM (ideal) |
| 4 | 120-130 or 165-180 WPM |
| 3 | 110-120 or 180-195 WPM |
| 2 | 100-110 or 195-210 WPM |
| 1 | Under 100 or over 210 WPM |

### Vocal Delivery (1-5)
How expressive and varied the speaker's voice is. A flat, monotone delivery scores
low even if the words are fine.

Measured using `pitch_cv` (normalized pitch variation). Normalization matters because
a deep male voice and a high female voice have very different raw pitch values — using
the normalized version makes the comparison fair across different speakers.

| Score | What it sounds like |
|---|---|
| 5 | Clearly expressive — emphasis, variation, voice matches meaning |
| 3 | Some variation, mostly even |
| 1 | Completely flat and monotone |

### Clarity (1-5)
How easy the speaker is to understand — clean articulation, coherent sentences, no
mumbling.

| Score | What it sounds like |
|---|---|
| 5 | Easy to follow, sentences are clean and complete |
| 1 | Hard to parse, mumbled, broken or incomplete sentences |

### Overall (1-5)
A holistic impression of the whole clip. This is NOT the average of the other three
scores — it is Claude's overall judgement of how compelling the delivery is as a
whole.

---

## What the output files are

Everything lands in `data/out/`. See `DATASHEET.md` for the full description of each
file. The short version:

- `sft_train.jsonl` — 211 clips to train on
- `sft_val.jsonl` — 27 clips to validate during training
- `sft_test.jsonl` — 27 clips to test at the end
- `metadata.csv` — the full dataset with all features and scores in one spreadsheet

Each JSONL line is one clip formatted as a conversation. The AI is given the measured
numbers and the transcript, and it has to produce the four scores. Training the small
model means teaching it to produce the same scores that Claude produced.

---

## Setup

**Requirements:** Python 3.9+, ffmpeg

Install ffmpeg on Windows:

```
winget install Gyan.FFmpeg
```

Then add ffmpeg to your current terminal session:

```
$env:PATH = "C:\Users\KCTEX--RAJESH\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.1-full_build\bin;" + $env:PATH
```

Install Python dependencies:

```
pip install -r requirements.txt
```

Add your Anthropic API key to a `.env` file in the project root:

```
ANTHROPIC_API_KEY=sk-ant-...
```

Run the tests to make sure everything is working:

```
python -m unittest discover -s src -t src
```

---

## Project layout

```
src/build_dataset.py     the main pipeline — runs all 7 stages
src/collect_sources.py   helper to bulk-add YouTube channels to sources.csv
src/test_logic.py        unit tests
config.yaml              settings (Whisper model size, clip length, etc.)
sources.csv              the list of YouTube videos to process
DATASHEET.md             description of the dataset for whoever is training the model
data/out/                the output files (gitignored — not committed to git)
```
