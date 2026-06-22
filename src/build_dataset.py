#!/usr/bin/env python3
"""
build_dataset.py - public-speaking SCORING dataset pipeline.

Stages (run in order, or --stage all):
    download    sources.csv      -> data/audio_raw/*.mp3          (yt-dlp)
    transcribe  audio_raw/       -> data/transcripts_raw/*.json   (whisper, word ts)
    segment     audio+transcript -> data/clips/*.mp3 + clips_meta.csv
    features    clips/           -> data/out/features.csv         (wpm, pauses, pitch)
    score       features.csv     -> data/out/labels.csv           (4 scores, each 1-5)
    assemble    features+labels  -> metadata.parquet + speaker-grouped splits
    export      metadata         -> sft_{train,val,test}.jsonl    (instruction format)

Usage:
    python src/build_dataset.py --stage all
    python src/build_dataset.py --stage features

The pure helpers below use ONLY the standard library and are unit-tested in
test_logic.py (run `python -m unittest discover -s src -t src`). All third-party imports
(yaml, whisper, librosa, pydub, anthropic, pandas) are done INSIDE the stage that
needs them, so you can run one stage without installing everything.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path


# ----------------------------- config & paths -----------------------------

def load_config(path="config.yaml"):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_dotenv(path=".env"):
    """Load KEY=VALUE lines from a .env file into os.environ (no dependency).
    Real environment variables take precedence over .env values."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.replace("export ", "").strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def get_paths(cfg):
    root = Path(cfg["paths"]["root"])
    d = {
        "root": root,
        "audio_raw": root / "audio_raw",
        "transcripts_raw": root / "transcripts_raw",
        "clips": root / "clips",
        "clip_transcripts": root / "clip_transcripts",
        "out": root / "out",
    }
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def source_id(url):
    """Stable short id for a source URL."""
    return hashlib.sha1(url.encode()).hexdigest()[:10]


def _read_csv(path):
    """Read a CSV, ignoring blank lines and '#' comment lines (sources.csv has them).
    Our data CSVs have no embedded newlines, so line-level filtering is safe."""
    with open(path, newline="", encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    return list(csv.DictReader(lines))


def _write_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys, seen = [], set()           # union of keys, preserving first-seen order
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ----------------------- pure helpers (UNIT TESTED) -----------------------

def normalize(token):
    return re.sub(r"[^\w']", "", token.lower())


def _marker_sets(markers):
    """Split discourse markers into a unigram set and a bigram set. Entries with a
    space (e.g. 'you know') become a bigram of normalized tokens."""
    unigrams, bigrams = set(), set()
    for m in markers:
        parts = [normalize(p) for p in str(m).split()]
        parts = [p for p in parts if p]
        if len(parts) == 1:
            unigrams.add(parts[0])
        elif len(parts) >= 2:
            bigrams.add((parts[0], parts[1]))
    return unigrams, bigrams


def compute_text_features(words, duration_s, core_fillers, discourse_markers,
                          pause_threshold=0.5):
    """words: list of {'word','start','end'}. Returns a feature dict.
    Pure function with no I/O - unit tested in test_logic.py.

    Core fillers (um/uh/er/ah) and discourse markers (like / you know / sort of)
    are measured separately; markers may be single tokens or bigrams.
    """
    n = len(words)
    norms = [normalize(w["word"]) for w in words]

    wpm = (n / duration_s * 60) if duration_s > 0 else 0.0

    core = {c.lower() for c in core_fillers}
    filler_count = sum(1 for t in norms if t in core)

    uni, bi = _marker_sets(discourse_markers)
    discourse_count = sum(1 for t in norms if t in uni)
    discourse_count += sum(1 for a, b in zip(norms, norms[1:]) if (a, b) in bi)

    filler_rate = (filler_count / n * 100) if n else 0.0
    discourse_rate = (discourse_count / n * 100) if n else 0.0

    pauses = []
    for a, b in zip(words, words[1:]):
        gap = b["start"] - a["end"]
        if gap >= pause_threshold:
            pauses.append(gap)

    return {
        "n_words": n,
        "wpm": round(wpm, 1),
        "filler_count": filler_count,
        "filler_rate": round(filler_rate, 2),
        "discourse_count": discourse_count,
        "discourse_rate": round(discourse_rate, 2),
        "pause_count": len(pauses),
        "mean_pause_s": round(sum(pauses) / len(pauses), 2) if pauses else 0.0,
        "longest_pause_s": round(max(pauses), 2) if pauses else 0.0,
    }


def chunk_words(words, lo, hi, pause_break=0.6):
    """Greedily group words into clips of lo..hi seconds, preferring to cut on a
    pause. Pure function - unit tested."""
    chunks, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        dur = cur[-1]["end"] - cur[0]["start"]
        next_gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 99.0
        if dur >= hi or (dur >= lo and next_gap >= pause_break):
            chunks.append(cur)
            cur = []
    if cur and (cur[-1]["end"] - cur[0]["start"]) >= lo * 0.5:
        chunks.append(cur)
    return chunks


def speaker_grouped_split(rows, ratios=(0.8, 0.1, 0.1), seed=13):
    """Assign train/val/test so ALL clips of one speaker land in the same split.
    Random splitting leaks a speaker's voice across train and test and inflates
    your metrics - this prevents that. Pure function - unit tested."""
    import random
    from collections import defaultdict

    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker_id"]].append(r)

    total = len(rows)
    targets = {"train": ratios[0] * total,
               "val": ratios[1] * total,
               "test": ratios[2] * total}
    counts = {"train": 0, "val": 0, "test": 0}

    speakers = list(by_spk.items())
    random.Random(seed).shuffle(speakers)
    speakers.sort(key=lambda kv: len(kv[1]), reverse=True)  # big speakers first

    for _, clips in speakers:
        split = max(counts, key=lambda s: targets[s] - counts[s])  # most headroom
        for c in clips:
            c["split"] = split
        counts[split] += len(clips)
    return rows


def auto_pacing(wpm):
    """Deterministic 1-5 pacing score from words-per-minute. A QA baseline, NOT the
    training target. Anchors from speaking-rate research; see schema.md."""
    w = wpm
    if 130 <= w <= 165:
        return 5
    if 120 <= w < 130 or 165 < w <= 180:
        return 4
    if 110 <= w < 120 or 180 < w <= 195:
        return 3
    if 100 <= w < 110 or 195 < w <= 210:
        return 2
    return 1


# ----------------------- scoring prompt helpers ---------------------------

SCORER_SYSTEM = (
    "You are a public-speaking delivery scorer. Given a 30-60s clip's measured "
    "features and transcript, rate four dimensions from 1 (poor) to 5 (excellent): "
    "pacing, vocal_delivery, clarity, overall. Ground each score in the "
    "rubric and the measured numbers. Reply with ONLY a JSON object of the four "
    "integer scores."
)

DIMS = ["pacing", "vocal_delivery", "clarity", "overall"]

# Features shown to the model. Kept IDENTICAL at label time and export time, so the
# SLM trains on exactly the input it will see at inference.
FEATURE_KEYS = ["wpm", "discourse_count", "discourse_rate", "pause_count",
                "longest_pause_s", "pitch_std", "pitch_cv", "energy_std"]


def _render_features(row):
    """Render the feature subset as compact JSON. Works for CSV-string rows (score
    stage) and pandas rows (export), coercing numbers and skipping blanks/NaN."""
    nums = {}
    for k in FEATURE_KEYS:
        if k not in row:
            continue
        v = row[k]
        if v is None or v == "":
            continue
        try:
            fv = float(v)
            if math.isnan(fv):
                continue
            v = int(fv) if fv.is_integer() else round(fv, 4)
        except (ValueError, TypeError):
            pass
        nums[k] = v
    return json.dumps(nums, indent=2)


def _score_prompt(rubric, row):
    return (
        SCORER_SYSTEM + "\n\n"
        f"=== RUBRIC ===\n{rubric}\n\n"
        f"=== MEASURED FEATURES ===\n{_render_features(row)}\n\n"
        f"=== TRANSCRIPT ===\n{row.get('text', '')}\n\n"
        "Return ONLY valid JSON, no prose, no markdown fences:\n"
        '{"pacing": 1-5, "vocal_delivery": 1-5, "clarity": 1-5, "overall": 1-5}'
    )


def _parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    return json.loads(text)


def _validate_scores(data):
    """Return a dict of 5 int scores in 1..5, or None if anything is off.
    Accepts a flat object or {'scores': {...}}."""
    if not isinstance(data, dict):
        return None
    scores = data.get("scores", data)
    if not isinstance(scores, dict):
        return None
    out = {}
    for k in DIMS:
        if k not in scores:
            return None
        try:
            v = int(round(float(scores[k])))
        except (ValueError, TypeError):
            return None
        if not (1 <= v <= 5):
            return None
        out[k] = v
    return out


def _score_clip(client, model, rubric, row, max_retries):
    prompt = _score_prompt(rubric, row)
    for attempt in range(1, max_retries + 1):
        try:
            msg = client.messages.create(
                model=model, max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(b.text for b in msg.content if b.type == "text")
            scores = _validate_scores(_parse_json(text))
            if scores:
                return scores
            print(f"    .. invalid scores (attempt {attempt}/{max_retries})")
        except Exception as ex:
            print(f"    .. scoring error (attempt {attempt}/{max_retries}): {ex}")
            time.sleep(min(2 ** attempt, 10))
    return None


# --------------------------------- stages ---------------------------------

def stage_download(cfg, P):
    import subprocess
    src = cfg["paths"].get("sources", "sources.csv")
    manifest = []
    for row in _read_csv(src):
        url = (row.get("url") or "").strip()
        if not url:
            continue
        sid = source_id(url)
        target = P["audio_raw"] / f"{sid}.mp3"
        if target.exists():
            print(f"  skip {sid} (already downloaded)")
        else:
            print(f"  download {sid}  {url}")
            try:
                subprocess.run(
                    ["yt-dlp", "-x", "--audio-format", "mp3",
                     "-o", str(P["audio_raw"] / f"{sid}.%(ext)s"), url],
                    check=True,
                )
            except Exception as ex:
                print(f"  !! download failed for {sid} ({url}): {ex} - skipping")
                continue
        manifest.append({**row, "source_id": sid, "audio": str(target)})
    _write_csv(P["root"] / "manifest.csv", manifest)
    print(f"  wrote manifest.csv ({len(manifest)} sources)")


def stage_transcribe(cfg, P):
    import whisper
    model = whisper.load_model(cfg["whisper"]["model"])
    for row in _read_csv(P["root"] / "manifest.csv"):
        sid = row["source_id"]
        out = P["transcripts_raw"] / f"{sid}.json"
        if out.exists():
            print(f"  skip {sid}")
            continue
        if not Path(row["audio"]).exists():
            print(f"  !! missing audio for {sid} - skipping")
            continue
        print(f"  transcribe {sid}")
        try:
            result = model.transcribe(
                row["audio"], word_timestamps=True,
                language=cfg["whisper"].get("language"),
            )
            with open(out, "w", encoding="utf-8") as f:
                json.dump(result, f)
        except Exception as ex:
            print(f"  !! transcribe failed for {sid}: {ex} - skipping")
            continue


def stage_segment(cfg, P):
    from pydub import AudioSegment
    lo = cfg["segment"]["clip_min_s"]
    hi = cfg["segment"]["clip_max_s"]
    max_clips = int(cfg["segment"].get("max_clips_per_source", 25))
    rows = []
    for row in _read_csv(P["root"] / "manifest.csv"):
        sid = row["source_id"]
        tj = P["transcripts_raw"] / f"{sid}.json"
        if not tj.exists():
            continue
        with open(tj, encoding="utf-8") as f:
            data = json.load(f)
        words = [w for seg in data.get("segments", []) for w in seg.get("words", [])]
        if not words:
            continue
        audio = AudioSegment.from_file(row["audio"])
        kept = 0
        for ch in chunk_words(words, lo, hi):
            if kept >= max_clips:
                break
            if len(ch) < 5:
                continue
            cid = f"{sid}_{kept:03d}"
            s, e = ch[0]["start"], ch[-1]["end"]
            audio[int(s * 1000):int(e * 1000)].export(
                P["clips"] / f"{cid}.mp3", format="mp3")
            with open(P["clip_transcripts"] / f"{cid}.json", "w", encoding="utf-8") as f:
                json.dump(
                    {"clip_id": cid, "words": ch,
                     "text": " ".join(w["word"] for w in ch).strip()}, f)
            rows.append({
                "clip_id": cid,
                "source_id": sid,
                "speaker_id": (row.get("speaker") or sid).strip(),
                "tier": row.get("quality_tier", ""),
                "category": row.get("category", ""),
                "license": row.get("license", ""),
                "source_url": row.get("url", ""),
                "start_s": round(s, 2),
                "end_s": round(e, 2),
                "duration_s": round(e - s, 2),
            })
            kept += 1
    _write_csv(P["out"] / "clips_meta.csv", rows)
    print(f"  wrote clips_meta.csv ({len(rows)} clips)")


def stage_features(cfg, P):
    import numpy as np
    import librosa
    core = cfg["features"]["core_fillers"]
    disc = cfg["features"].get("discourse_markers", [])
    pause_th = float(cfg["features"].get("pause_threshold_s", 0.5))
    rows = []
    for m in _read_csv(P["out"] / "clips_meta.csv"):
        cid = m["clip_id"]
        with open(P["clip_transcripts"] / f"{cid}.json", encoding="utf-8") as f:
            ct = json.load(f)
        feats = compute_text_features(ct["words"], float(m["duration_s"]),
                                      core, disc, pause_th)

        y, sr = librosa.load(P["clips"] / f"{cid}.mp3")
        f0 = librosa.yin(y, fmin=70, fmax=400, sr=sr)
        f0 = f0[np.isfinite(f0)]
        rms = librosa.feature.rms(y=y)[0]
        pitch_mean = round(float(np.mean(f0)), 1) if len(f0) else 0.0
        pitch_std = round(float(np.std(f0)), 1) if len(f0) else 0.0
        feats.update({
            "pitch_mean": pitch_mean,
            "pitch_std": pitch_std,
            "pitch_cv": round(pitch_std / pitch_mean, 3) if pitch_mean else 0.0,
            "energy_mean": round(float(np.mean(rms)), 4),
            "energy_std": round(float(np.std(rms)), 4),
        })
        rows.append({**m, **feats, "text": ct["text"]})
    _write_csv(P["out"] / "features.csv", rows)
    print(f"  wrote features.csv ({len(rows)} clips)")


def stage_score(cfg, P):
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    model = cfg["scoring"]["model"]
    max_retries = int(cfg["scoring"].get("max_retries", 3))
    rubric = Path("schema.md").read_text(encoding="utf-8")

    out_path = P["out"] / "labels.csv"
    labeled = _read_csv(out_path) if out_path.exists() else []
    done = {r["clip_id"] for r in labeled}

    for r in _read_csv(P["out"] / "features.csv"):
        if r["clip_id"] in done:
            continue
        scores = _score_clip(client, model, rubric, r, max_retries)
        if scores is None:
            print(f"  !! giving up on {r['clip_id']}")
            continue
        labeled.append({
            "clip_id": r["clip_id"],
            **{f"score_{k}": scores[k] for k in DIMS},
            "auto_pacing": auto_pacing(float(r.get("wpm") or 0)),
            "label_source": "llm_draft",
        })
        _write_csv(out_path, labeled)  # checkpoint after every row (resumable)
        print(f"  scored {r['clip_id']}  {scores}")
    print(f"  wrote labels.csv ({len(labeled)} clips)")


def stage_assemble(cfg, P):
    import pandas as pd
    feats = pd.read_csv(P["out"] / "features.csv")
    labels_path = P["out"] / "labels.csv"
    if labels_path.exists() and labels_path.stat().st_size > 0:
        df = feats.merge(pd.read_csv(labels_path), on="clip_id", how="left")
    else:
        print("  (no labels.csv yet - assembling features only)")
        df = feats

    rows = speaker_grouped_split(
        df.to_dict("records"),
        tuple(cfg["split"]["ratios"]),
        cfg["split"]["seed"],
    )
    df = pd.DataFrame(rows)
    df.to_parquet(P["out"] / "metadata.parquet", index=False)
    df.to_csv(P["out"] / "metadata.csv", index=False)

    print("  split sizes:\n", df["split"].value_counts().to_string())
    if "score_overall" in df.columns:
        print("  overall-score balance:\n",
              df["score_overall"].value_counts().sort_index().to_string())
    print(f"  wrote metadata.parquet / metadata.csv ({len(df)} clips)")


def stage_export(cfg, P):
    """Emit instruction-format JSONL for SLM fine-tuning, split by `split`."""
    import pandas as pd
    meta = P["out"] / "metadata.parquet"
    if not meta.exists():
        print("  (no metadata.parquet - run assemble first)")
        return
    df = pd.read_parquet(meta)
    score_cols = [f"score_{d}" for d in DIMS]
    if not all(c in df.columns for c in score_cols):
        print("  (no score_* columns - run the score stage first; nothing to export)")
        return

    counts = {"train": 0, "val": 0, "test": 0}
    writers = {s: open(P["out"] / f"sft_{s}.jsonl", "w", encoding="utf-8")
               for s in counts}
    try:
        for _, row in df.iterrows():
            if any(pd.isna(row[c]) for c in score_cols):
                continue
            split = row.get("split", "train")
            if split not in writers:
                split = "train"
            user = ("FEATURES:\n" + _render_features(row) +
                    "\n\nTRANSCRIPT:\n" + str(row.get("text", "")))
            assistant = json.dumps({d: int(row[f"score_{d}"]) for d in DIMS})
            obj = {"messages": [
                {"role": "system", "content": SCORER_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]}
            writers[split].write(json.dumps(obj, ensure_ascii=False) + "\n")
            counts[split] += 1
    finally:
        for w in writers.values():
            w.close()
    print(f"  wrote sft_train/val/test.jsonl  {counts}")


STAGES = {
    "download": stage_download,
    "transcribe": stage_transcribe,
    "segment": stage_segment,
    "features": stage_features,
    "score": stage_score,
    "assemble": stage_assemble,
    "export": stage_export,
}
ORDER = ["download", "transcribe", "segment", "features", "score", "assemble", "export"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all"] + ORDER)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    _load_dotenv()
    cfg = load_config(args.config)
    P = get_paths(cfg)
    stages = ORDER if args.stage == "all" else [args.stage]
    for s in stages:
        print(f"\n=== {s} ===")
        STAGES[s](cfg, P)


if __name__ == "__main__":
    main()
