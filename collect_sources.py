#!/usr/bin/env python3
"""
collect_sources.py - expand a YouTube channel or playlist into sources.csv rows.

You never copy URLs by hand. You decide ONE tier for the whole source, run this
once, and it appends a row per video with the tier stamped. Dedupes against what's
already in the file, so you can run it repeatedly to keep adding sources.

Examples:
    # a multi-speaker channel (TED): one tier, speaker keyed per video
    python collect_sources.py "https://www.youtube.com/@TED/videos" \
        --tier good --speaker-from-title --limit 40

    # one person's own channel: force a single speaker name
    python collect_sources.py "https://www.youtube.com/@somespeaker/videos" \
        --tier amateur --speaker "Alex Lim"

    # a playlist of student talks
    python collect_sources.py "PLAYLIST_URL" --tier amateur --category classroom
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

COLS = ["url", "speaker", "category", "license", "quality_tier"]


def fetch_entries(url, limit=None):
    """Ask yt-dlp for the video list WITHOUT downloading anything."""
    out = subprocess.run(
        ["yt-dlp", "--flat-playlist", "-J", url],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    entries = data.get("entries") or [data]   # single video -> wrap it
    if limit:
        entries = entries[:limit]
    rows = []
    for e in entries:
        vid = e.get("id")
        if not vid:
            continue
        rows.append({
            "url": f"https://www.youtube.com/watch?v={vid}",
            "title": (e.get("title") or "").strip(),
        })
    return rows


def speaker_for(title, use_title, forced):
    """Decide the speaker key.
    - forced name  -> use it for every video (single-person source)
    - use_title    -> the full title, which is unique per video. Ugly but SAFE:
                      it guarantees one speaker-group per video, so no speaker
                      leaks across the train/test split. Good for TED-type
                      channels where every video is a different person.
    - neither      -> blank, you fill it in.
    """
    if forced:
        return forced
    if use_title:
        return title
    return ""


def merge_rows(existing, new_rows):
    """Keep real existing rows, drop template/placeholder rows, append new uniques."""
    seen, keep = set(), []
    for r in existing:
        u = (r.get("url") or "").strip()
        if u.startswith("http") and "REPLACE_ME" not in u and u not in seen:
            keep.append(r)
            seen.add(u)
    added = []
    for r in new_rows:
        if r["url"] not in seen:
            added.append(r)
            seen.add(r["url"])
    return keep, added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", help="channel, playlist, or single video URL")
    ap.add_argument("--tier", required=True, choices=["good", "amateur"])
    ap.add_argument("--category", default="")
    ap.add_argument("--license", default="standard")
    ap.add_argument("--speaker", default=None,
                    help="force ONE speaker name for every video (single-person source)")
    ap.add_argument("--speaker-from-title", action="store_true",
                    help="use the video title as the speaker key (multi-speaker source)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="sources.csv")
    args = ap.parse_args()

    entries = fetch_entries(args.url, args.limit)
    new_rows = [{
        "url": e["url"],
        "speaker": speaker_for(e["title"], args.speaker_from_title, args.speaker),
        "category": args.category,
        "license": args.license,
        "quality_tier": args.tier,
    } for e in entries]

    out = Path(args.out)
    existing = list(csv.DictReader(open(out))) if out.exists() else []
    keep, added = merge_rows(existing, new_rows)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in keep + added:
            w.writerow({k: r.get(k, "") for k in COLS})

    print(f"found {len(entries)} videos, added {len(added)} new, "
          f"skipped {len(entries) - len(added)} duplicate(s)")
    blanks = sum(1 for r in added if not r["speaker"])
    if blanks:
        print(f"note: {blanks} new rows have a blank speaker - fill them in, or "
              f"re-run with --speaker / --speaker-from-title, so the split groups right.")


if __name__ == "__main__":
    main()
