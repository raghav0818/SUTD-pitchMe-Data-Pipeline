#!/usr/bin/env python3
"""
build_dataset.py - public speaking feedback + scoring dataset pipeline.

Stages (run in order, or --stage all):
    download    sources.csv      -> data/audio_raw/*.mp3          (yt-dlp)
    transcribe  audio_raw/       -> data/transcripts_raw/*.json   (whisper, word ts)
    segment     audio+transcript -> data/clips/*.mp3 + clips_meta.csv
    features    clips/           -> data/out/features.csv         (wpm, fillers, pitch)
    feedback    features.csv     -> data/out/labels.csv           (scores + feedback)
    assemble    features+labels  -> metadata.parquet + speaker-grouped splits

Usage:
    python build_dataset.py --stage all
    python build_dataset.py --stage features
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

# NOTE: all third-party imports (yaml, whisper, librosa, pydub, anthropic, pandas)
# are done INSIDE the stage that needs them, so you can run one stage without
# installing everything, and so the pure helpers below can be unit-tested with
# only the standard library.


# ----------------------------- config & paths -----------------------------

def load_config(path="config.yaml"):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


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
    with open(path) as f:
        return list(csv.DictReader(f))


def _write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ----------------------- pure helpers (UNIT TESTED) -----------------------

def normalize(token):
    return re.sub(r"[^\w']", "", token.lower())


def compute_text_features(words, duration_s, filler_words):
    """words: list of {'word','start','end'}. Returns a feature dict.
    Pure function with no I/O — unit tested in test_logic.py."""
    n = len(words)
    wpm = (n / duration_s * 60) if duration_s > 0 else 0.0

    fset = {w.lower() for w in filler_words}
    fillers = sum(1 for w in words if normalize(w["word"]) in fset)
    filler_rate = (fillers / n * 100) if n else 0.0

    PAUSE = 0.5  # seconds; gap above this counts as a pause
    pauses = []
    for a, b in zip(words, words[1:]):
        gap = b["start"] - a["end"]
        if gap >= PAUSE:
            pauses.append(gap)

    return {
        "n_words": n,
        "wpm": round(wpm, 1),
        "filler_count": fillers,
        "filler_rate": round(filler_rate, 2),
        "pause_count": len(pauses),
        "mean_pause_s": round(sum(pauses) / len(pauses), 2) if pauses else 0.0,
        "longest_pause_s": round(max(pauses), 2) if pauses else 0.0,
    }


def chunk_words(words, lo, hi, pause_break=0.6):
    """Greedily group words into clips of lo..hi seconds, preferring to cut on a
    pause. Pure function — unit tested."""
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
    your metrics — this prevents that. Pure function — unit tested."""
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


# --------------------------------- stages ---------------------------------

def stage_download(cfg, P):
    import subprocess
    src = cfg["paths"].get("sources", "sources.csv")
    manifest = []
    for row in _read_csv(src):
        url = (row.get("url") or "").strip()
        if not url or url.startswith("#"):
            continue
        sid = source_id(url)
        target = P["audio_raw"] / f"{sid}.mp3"
        if target.exists():
            print(f"  skip {sid} (already downloaded)")
        else:
            print(f"  download {sid}  {url}")
            subprocess.run(
                ["yt-dlp", "-x", "--audio-format", "mp3",
                 "-o", str(P["audio_raw"] / f"{sid}.%(ext)s"), url],
                check=True,
            )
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
        print(f"  transcribe {sid}")
        result = model.transcribe(
            row["audio"], word_timestamps=True,
            language=cfg["whisper"].get("language"),
        )
        json.dump(result, open(out, "w"))


def stage_segment(cfg, P):
    from pydub import AudioSegment
    lo = cfg["segment"]["clip_min_s"]
    hi = cfg["segment"]["clip_max_s"]
    rows = []
    for row in _read_csv(P["root"] / "manifest.csv"):
        sid = row["source_id"]
        tj = P["transcripts_raw"] / f"{sid}.json"
        if not tj.exists():
            continue
        data = json.load(open(tj))
        words = [w for seg in data["segments"] for w in seg.get("words", [])]
        if not words:
            continue
        audio = AudioSegment.from_file(row["audio"])
        for i, ch in enumerate(chunk_words(words, lo, hi)):
            cid = f"{sid}_{i:03d}"
            s, e = ch[0]["start"], ch[-1]["end"]
            audio[int(s * 1000):int(e * 1000)].export(
                P["clips"] / f"{cid}.mp3", format="mp3")
            json.dump(
                {"clip_id": cid,
                 "words": ch,
                 "text": " ".join(w["word"] for w in ch).strip()},
                open(P["clip_transcripts"] / f"{cid}.json", "w"),
            )
            rows.append({
                "clip_id": cid,
                "source_id": sid,
                "speaker_id": (row.get("speaker") or sid).strip(),
                "tier": row.get("quality_tier", ""),
                "source_url": row["url"],
                "start_s": round(s, 2),
                "end_s": round(e, 2),
                "duration_s": round(e - s, 2),
            })
    _write_csv(P["out"] / "clips_meta.csv", rows)
    print(f"  wrote clips_meta.csv ({len(rows)} clips)")


def stage_features(cfg, P):
    import numpy as np
    import librosa
    fw = cfg["features"]["filler_words"]
    rows = []
    for m in _read_csv(P["out"] / "clips_meta.csv"):
        cid = m["clip_id"]
        ct = json.load(open(P["clip_transcripts"] / f"{cid}.json"))
        feats = compute_text_features(ct["words"], float(m["duration_s"]), fw)

        y, sr = librosa.load(P["clips"] / f"{cid}.mp3")
        f0 = librosa.yin(y, fmin=70, fmax=400, sr=sr)
        f0 = f0[np.isfinite(f0)]
        rms = librosa.feature.rms(y=y)[0]
        feats.update({
            "pitch_mean": round(float(np.mean(f0)), 1) if len(f0) else 0.0,
            "pitch_std": round(float(np.std(f0)), 1) if len(f0) else 0.0,
            "energy_mean": round(float(np.mean(rms)), 4),
            "energy_std": round(float(np.std(rms)), 4),
        })
        rows.append({**m, **feats, "text": ct["text"]})
    _write_csv(P["out"] / "features.csv", rows)
    print(f"  wrote features.csv ({len(rows)} clips)")


def _feedback_prompt(rubric, row):
    keep = ["wpm", "filler_count", "filler_rate", "pause_count",
            "longest_pause_s", "pitch_std", "energy_std"]
    nums = {k: row[k] for k in keep if k in row}
    return (
        "You are a public-speaking coach. Score this clip and write feedback, "
        "using the rubric below. Ground every comment in the measured numbers.\n\n"
        f"=== RUBRIC ===\n{rubric}\n\n"
        f"=== MEASURED FEATURES ===\n{json.dumps(nums, indent=2)}\n\n"
        f"=== TRANSCRIPT ===\n{row.get('text','')}\n\n"
        "Return ONLY valid JSON, no prose, no markdown fences:\n"
        '{"scores": {"pacing": 1-5, "fluency": 1-5, "vocal_delivery": 1-5, '
        '"clarity": 1-5, "overall": 1-5}, '
        '"feedback": "2-4 sentences, specific and actionable"}'
    )


def _parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    return json.loads(text)


def stage_feedback(cfg, P):
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    model = cfg["feedback"]["model"]
    rubric = Path("schema.md").read_text()

    out_path = P["out"] / "labels.csv"
    labeled = _read_csv(out_path) if out_path.exists() else []
    done = {r["clip_id"] for r in labeled}

    for r in _read_csv(P["out"] / "features.csv"):
        if r["clip_id"] in done:
            continue
        msg = client.messages.create(
            model=model, max_tokens=600,
            messages=[{"role": "user", "content": _feedback_prompt(rubric, r)}],
        )
        text = "".join(b.text for b in msg.content if b.type == "text")
        try:
            data = _parse_json(text)
        except Exception as ex:
            print(f"  !! parse failed for {r['clip_id']}: {ex}")
            continue
        labeled.append({
            "clip_id": r["clip_id"],
            **{f"score_{k}": v for k, v in data["scores"].items()},
            "feedback": data["feedback"],
            "label_source": "llm_draft",
        })
        _write_csv(out_path, labeled)  # checkpoint after every row (resumable)
        print(f"  labeled {r['clip_id']}")
    print(f"  wrote labels.csv ({len(labeled)} clips)")


def stage_assemble(cfg, P):
    import pandas as pd
    feats = pd.read_csv(P["out"] / "features.csv")
    labels_path = P["out"] / "labels.csv"
    if labels_path.exists():
        df = feats.merge(pd.read_csv(labels_path), on="clip_id", how="left")
    else:
        print("  (no labels.csv yet — assembling features only)")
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


STAGES = {
    "download": stage_download,
    "transcribe": stage_transcribe,
    "segment": stage_segment,
    "features": stage_features,
    "feedback": stage_feedback,
    "assemble": stage_assemble,
}
ORDER = ["download", "transcribe", "segment", "features", "feedback", "assemble"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all"] + ORDER)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    P = get_paths(cfg)
    stages = ORDER if args.stage == "all" else [args.stage]
    for s in stages:
        print(f"\n=== {s} ===")
        STAGES[s](cfg, P)


if __name__ == "__main__":
    main()
