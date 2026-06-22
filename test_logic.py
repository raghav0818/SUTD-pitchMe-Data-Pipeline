#!/usr/bin/env python3
"""
test_logic.py - zero-dependency unit tests for the pure helpers in build_dataset.py.

Run with:
    python -m unittest test_logic

These tests use ONLY the Python standard library (unittest). They exercise the
pure, deterministic helpers and follow the contract in
docs/superpowers/specs/2026-06-22-pitchme-dataset-design.md (the SPEC, which is
the single source of truth even where build_dataset.py currently differs).
"""

import unittest

from build_dataset import (
    normalize,
    compute_text_features,
    chunk_words,
    speaker_grouped_split,
    auto_pacing,
    auto_fluency,
)


# --------------------------------------------------------------------------- #
# helpers for building deterministic test fixtures
# --------------------------------------------------------------------------- #

def make_word(word, start, end):
    """Build one {'word','start','end'} token dict."""
    return {"word": word, "start": start, "end": end}


def make_words(specs):
    """Build a list of word dicts from (word, start, end) tuples."""
    return [make_word(w, s, e) for (w, s, e) in specs]


def contiguous_words(tokens, start=0.0, dur=0.1):
    """Build back-to-back words (no gaps) of equal duration, starting at `start`.

    Useful when we only care about word *count* / wpm and want zero pauses.
    """
    out = []
    t = start
    for tok in tokens:
        out.append(make_word(tok, round(t, 6), round(t + dur, 6)))
        t += dur
    return out


# default config-derived vocab (mirrors config.yaml in the spec)
CORE_FILLERS = ["um", "uh", "er", "ah", "mm", "hmm"]
DISCOURSE_MARKERS = [
    "like", "basically", "actually", "literally", "so",
    "you know", "i mean", "sort of", "kind of",
]


# --------------------------------------------------------------------------- #
# normalize
# --------------------------------------------------------------------------- #

class TestNormalize(unittest.TestCase):
    def test_lowercases(self):
        self.assertEqual(normalize("HELLO"), "hello")
        self.assertEqual(normalize("MixedCase"), "mixedcase")

    def test_strips_trailing_punctuation(self):
        self.assertEqual(normalize("word."), "word")
        self.assertEqual(normalize("word,"), "word")
        self.assertEqual(normalize("word!?"), "word")

    def test_strips_surrounding_punctuation(self):
        self.assertEqual(normalize('"quoted"'), "quoted")
        self.assertEqual(normalize("(paren)"), "paren")

    def test_preserves_apostrophe(self):
        self.assertEqual(normalize("don't"), "don't")
        self.assertEqual(normalize("It's"), "it's")
        self.assertEqual(normalize("y'all,"), "y'all")

    def test_keeps_word_chars_only(self):
        # underscores and digits are word chars and are kept
        self.assertEqual(normalize("um_uh"), "um_uh")
        self.assertEqual(normalize("plan9!"), "plan9")

    def test_strips_everything_from_pure_punctuation(self):
        self.assertEqual(normalize("--"), "")
        self.assertEqual(normalize("..."), "")


# --------------------------------------------------------------------------- #
# compute_text_features
# --------------------------------------------------------------------------- #

class TestComputeTextFeaturesWpm(unittest.TestCase):
    def test_wpm_math_and_n_words(self):
        # 6 words over 2.0s -> 6 / 2 * 60 = 180.0 wpm
        words = contiguous_words(["one", "two", "three", "four", "five", "six"])
        feats = compute_text_features(words, 2.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["n_words"], 6)
        self.assertAlmostEqual(feats["wpm"], 180.0, places=1)

    def test_wpm_rounded_to_one_decimal(self):
        # 10 words over 7.0s -> 85.714... -> 85.7
        words = contiguous_words([f"w{i}" for i in range(10)])
        feats = compute_text_features(words, 7.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["wpm"], round(10 / 7.0 * 60, 1))
        self.assertAlmostEqual(feats["wpm"], 85.7, places=1)


class TestComputeTextFeaturesFillers(unittest.TestCase):
    def test_core_filler_count(self):
        # 2 core fillers (um, uh) out of 5 words
        words = contiguous_words(["um", "hello", "uh", "world", "today"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["filler_count"], 2)

    def test_core_filler_rate_per_100_words(self):
        # 2 fillers / 5 words * 100 = 40.0
        words = contiguous_words(["um", "hello", "uh", "world", "today"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertAlmostEqual(feats["filler_rate"], 40.0, places=2)

    def test_filler_matching_is_normalized(self):
        # punctuation/case around the token must not block the match
        words = contiguous_words(["Um,", "UH.", "hello", "world"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["filler_count"], 2)

    def test_discourse_markers_do_not_count_as_core_fillers(self):
        # "like" / "actually" are discourse, NOT core fillers
        words = contiguous_words(["like", "actually", "hello"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["filler_count"], 0)


class TestComputeTextFeaturesDiscourse(unittest.TestCase):
    def test_single_token_discourse_count(self):
        # "like" and "so" are single-token discourse markers
        words = contiguous_words(["like", "this", "so", "yeah"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["discourse_count"], 2)

    def test_single_token_discourse_rate(self):
        # 2 discourse / 4 words * 100 = 50.0
        words = contiguous_words(["like", "this", "so", "yeah"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertAlmostEqual(feats["discourse_rate"], 50.0, places=2)

    def test_bigram_discourse_you_know(self):
        # "you know" is a bigram marker -> two consecutive tokens form ONE hit
        words = contiguous_words(["i", "think", "you", "know", "right"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["discourse_count"], 1)

    def test_bigram_discourse_normalized_tokens(self):
        # case/punctuation on the two tokens must not block the bigram match
        words = contiguous_words(["You,", "Know.", "stuff"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["discourse_count"], 1)

    def test_bigram_does_not_match_when_split(self):
        # "you" then a different word, then "know" -> NOT a "you know" bigram hit
        words = contiguous_words(["you", "really", "know", "things"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        # neither "you" nor "know" is a single-token marker, so 0
        self.assertEqual(feats["discourse_count"], 0)

    def test_mixed_single_and_bigram_discourse(self):
        # "like" (single) + "you know" (bigram) = 2 discourse hits
        words = contiguous_words(["like", "you", "know", "what", "i", "mean"])
        # "like" -> 1, "you know" -> 1, "i mean" -> 1  => 3
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["discourse_count"], 3)


class TestComputeTextFeaturesPauses(unittest.TestCase):
    def test_pause_detection_at_threshold_boundary(self):
        # gap exactly == threshold (0.5) counts as a pause (>= threshold)
        words = make_words([
            ("a", 0.0, 1.0),
            ("b", 1.5, 2.0),   # gap = 0.5 -> counts
        ])
        feats = compute_text_features(words, 60.0, CORE_FILLERS,
                                      DISCOURSE_MARKERS, pause_threshold=0.5)
        self.assertEqual(feats["pause_count"], 1)
        self.assertAlmostEqual(feats["longest_pause_s"], 0.5, places=2)
        self.assertAlmostEqual(feats["mean_pause_s"], 0.5, places=2)

    def test_gap_just_below_threshold_is_not_a_pause(self):
        words = make_words([
            ("a", 0.0, 1.0),
            ("b", 1.49, 2.0),   # gap = 0.49 -> not a pause
        ])
        feats = compute_text_features(words, 60.0, CORE_FILLERS,
                                      DISCOURSE_MARKERS, pause_threshold=0.5)
        self.assertEqual(feats["pause_count"], 0)
        self.assertEqual(feats["mean_pause_s"], 0.0)
        self.assertEqual(feats["longest_pause_s"], 0.0)

    def test_multiple_pauses_mean_and_longest(self):
        words = make_words([
            ("a", 0.0, 1.0),
            ("b", 2.0, 2.5),    # gap = 1.0  -> pause
            ("c", 3.0, 3.5),    # gap = 0.5  -> pause
            ("d", 3.6, 4.0),    # gap = 0.1  -> not a pause
        ])
        feats = compute_text_features(words, 60.0, CORE_FILLERS,
                                      DISCOURSE_MARKERS, pause_threshold=0.5)
        self.assertEqual(feats["pause_count"], 2)
        self.assertAlmostEqual(feats["longest_pause_s"], 1.0, places=2)
        self.assertAlmostEqual(feats["mean_pause_s"], round((1.0 + 0.5) / 2, 2),
                               places=2)

    def test_custom_pause_threshold(self):
        # raise threshold so the 0.5 gap no longer counts
        words = make_words([
            ("a", 0.0, 1.0),
            ("b", 1.5, 2.0),   # gap = 0.5
        ])
        feats = compute_text_features(words, 60.0, CORE_FILLERS,
                                      DISCOURSE_MARKERS, pause_threshold=0.6)
        self.assertEqual(feats["pause_count"], 0)

    def test_default_pause_threshold_is_half_second(self):
        # omitting pause_threshold should behave like 0.5
        words = make_words([
            ("a", 0.0, 1.0),
            ("b", 1.5, 2.0),   # gap = 0.5
        ])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["pause_count"], 1)


class TestComputeTextFeaturesEmpty(unittest.TestCase):
    def test_empty_words_does_not_raise(self):
        # n_words == 0 must NOT raise ZeroDivisionError
        try:
            feats = compute_text_features([], 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        except ZeroDivisionError:
            self.fail("compute_text_features raised ZeroDivisionError on empty input")
        self.assertEqual(feats["n_words"], 0)

    def test_empty_words_zeroed_fields(self):
        feats = compute_text_features([], 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        self.assertEqual(feats["wpm"], 0.0)
        self.assertEqual(feats["filler_count"], 0)
        self.assertEqual(feats["filler_rate"], 0.0)
        self.assertEqual(feats["discourse_count"], 0)
        self.assertEqual(feats["discourse_rate"], 0.0)
        self.assertEqual(feats["pause_count"], 0)
        self.assertEqual(feats["mean_pause_s"], 0.0)
        self.assertEqual(feats["longest_pause_s"], 0.0)

    def test_zero_duration_does_not_raise(self):
        # duration_s == 0 must not blow up wpm
        words = contiguous_words(["a", "b", "c"])
        try:
            feats = compute_text_features(words, 0.0, CORE_FILLERS, DISCOURSE_MARKERS)
        except ZeroDivisionError:
            self.fail("compute_text_features raised ZeroDivisionError on zero duration")
        self.assertEqual(feats["wpm"], 0.0)
        # words are still counted even if duration is zero
        self.assertEqual(feats["n_words"], 3)

    def test_returns_all_expected_keys(self):
        words = contiguous_words(["a", "b"])
        feats = compute_text_features(words, 60.0, CORE_FILLERS, DISCOURSE_MARKERS)
        expected = {
            "n_words", "wpm", "filler_count", "filler_rate",
            "discourse_count", "discourse_rate",
            "pause_count", "mean_pause_s", "longest_pause_s",
        }
        self.assertTrue(expected.issubset(set(feats.keys())))


# --------------------------------------------------------------------------- #
# chunk_words
# --------------------------------------------------------------------------- #

class TestChunkWords(unittest.TestCase):
    def test_chunk_closes_on_pause_after_lo(self):
        # lo=2, hi=10, pause_break=0.6
        # words 0..2 reach dur >= lo (2.0) and the gap to word 3 is 0.6 -> close.
        words = make_words([
            ("a", 0.0, 0.5),
            ("b", 0.6, 1.1),
            ("c", 1.2, 2.0),   # dur from a.start = 2.0 >= lo
            # gap c.end(2.0) -> d.start(2.6) = 0.6 >= pause_break -> CLOSE here
            ("d", 2.6, 3.0),
            ("e", 3.1, 4.0),   # trailing chunk [d,e] dur 1.4 >= lo*0.5 (1.0) -> kept
        ])
        chunks = chunk_words(words, lo=2.0, hi=10.0, pause_break=0.6)
        self.assertEqual(len(chunks), 2)
        self.assertEqual([w["word"] for w in chunks[0]], ["a", "b", "c"])
        self.assertEqual([w["word"] for w in chunks[1]], ["d", "e"])

    def test_no_close_when_below_lo_even_with_pause(self):
        # A big gap before reaching lo should NOT close the chunk.
        words = make_words([
            ("a", 0.0, 0.4),
            # gap = 1.0 (>= pause_break) but dur so far is only 0.4 < lo
            ("b", 1.4, 1.8),
            ("c", 1.9, 5.0),   # now dur >= lo, no pause after -> rolls to trailing
        ])
        chunks = chunk_words(words, lo=2.0, hi=10.0, pause_break=0.6)
        # everything stays in one chunk (trailing kept: dur 5.0 >= lo*0.5)
        self.assertEqual(len(chunks), 1)
        self.assertEqual([w["word"] for w in chunks[0]], ["a", "b", "c"])

    def test_hard_close_at_hi_without_pause(self):
        # No gaps at all; chunk must hard-close once dur >= hi.
        words = make_words([
            ("a", 0.0, 1.0),
            ("b", 1.0, 2.0),
            ("c", 2.0, 3.0),   # dur = 3.0 >= hi -> CLOSE even with no pause
            ("d", 3.0, 4.0),
            ("e", 4.0, 5.0),
            ("f", 5.0, 6.0),   # dur = 3.0 >= hi -> CLOSE
        ])
        chunks = chunk_words(words, lo=1.0, hi=3.0, pause_break=0.6)
        self.assertEqual(len(chunks), 2)
        self.assertEqual([w["word"] for w in chunks[0]], ["a", "b", "c"])
        self.assertEqual([w["word"] for w in chunks[1]], ["d", "e", "f"])

    def test_trailing_chunk_kept_when_long_enough(self):
        # After a clean close, a trailing chunk with dur >= lo*0.5 is kept.
        words = make_words([
            ("a", 0.0, 1.0),
            ("b", 1.0, 2.0),   # dur=2.0 >= hi=2.0 -> close
            ("c", 2.0, 3.1),   # trailing dur = 1.1 >= lo*0.5 (1.0) -> KEEP
        ])
        chunks = chunk_words(words, lo=2.0, hi=2.0, pause_break=0.6)
        self.assertEqual(len(chunks), 2)
        self.assertEqual([w["word"] for w in chunks[1]], ["c"])

    def test_tiny_trailing_chunk_dropped(self):
        # A trailing chunk with dur < lo*0.5 is dropped.
        words = make_words([
            ("a", 0.0, 1.0),
            ("b", 1.0, 2.0),   # dur=2.0 >= hi=2.0 -> close
            ("c", 2.0, 2.3),   # trailing dur = 0.3 < lo*0.5 (1.0) -> DROP
        ])
        chunks = chunk_words(words, lo=2.0, hi=2.0, pause_break=0.6)
        self.assertEqual(len(chunks), 1)
        self.assertEqual([w["word"] for w in chunks[0]], ["a", "b"])

    def test_single_short_clip_dropped(self):
        # One tiny clip below lo*0.5 -> no chunks at all.
        words = make_words([("a", 0.0, 0.3)])
        chunks = chunk_words(words, lo=2.0, hi=10.0, pause_break=0.6)
        self.assertEqual(chunks, [])

    def test_empty_input_returns_empty(self):
        self.assertEqual(chunk_words([], lo=2.0, hi=10.0), [])

    def test_no_word_lost_or_duplicated(self):
        # Sanity: every input word appears exactly once across kept chunks,
        # in order, when nothing is dropped.
        words = make_words([
            ("a", 0.0, 1.0),
            ("b", 1.0, 2.0),
            ("c", 2.0, 3.0),
            ("d", 3.0, 4.0),
        ])
        chunks = chunk_words(words, lo=1.5, hi=2.0, pause_break=0.6)
        flat = [w["word"] for ch in chunks for w in ch]
        self.assertEqual(flat, ["a", "b", "c", "d"])


# --------------------------------------------------------------------------- #
# speaker_grouped_split
# --------------------------------------------------------------------------- #

def make_rows(spec):
    """spec: list of (speaker_id, n_clips). Returns flat list of clip rows."""
    rows = []
    for spk, n in spec:
        for i in range(n):
            rows.append({"speaker_id": spk, "clip_id": f"{spk}_{i}"})
    return rows


class TestSpeakerGroupedSplit(unittest.TestCase):
    def test_assigns_valid_split_to_every_row(self):
        rows = make_rows([(f"spk{i}", 1) for i in range(20)])
        out = speaker_grouped_split(rows, ratios=(0.8, 0.1, 0.1), seed=13)
        for r in out:
            self.assertIn(r["split"], {"train", "val", "test"})

    def test_no_speaker_spans_multiple_splits(self):
        # several speakers with multiple clips each
        rows = make_rows([("a", 5), ("b", 4), ("c", 6), ("d", 3),
                          ("e", 2), ("f", 7), ("g", 1), ("h", 8)])
        out = speaker_grouped_split(rows, ratios=(0.8, 0.1, 0.1), seed=13)

        spk_to_splits = {}
        for r in out:
            spk_to_splits.setdefault(r["speaker_id"], set()).add(r["split"])
        for spk, splits in spk_to_splits.items():
            self.assertEqual(len(splits), 1,
                             f"speaker {spk} leaked across splits: {splits}")

    def test_deterministic_with_same_seed(self):
        rows1 = make_rows([(f"spk{i}", (i % 4) + 1) for i in range(30)])
        rows2 = make_rows([(f"spk{i}", (i % 4) + 1) for i in range(30)])
        out1 = speaker_grouped_split(rows1, seed=13)
        out2 = speaker_grouped_split(rows2, seed=13)
        a = {r["clip_id"]: r["split"] for r in out1}
        b = {r["clip_id"]: r["split"] for r in out2}
        self.assertEqual(a, b)

    def test_ratios_roughly_honored_with_many_single_clip_speakers(self):
        # 1000 single-clip speakers -> sizes should be near 800/100/100
        rows = make_rows([(f"spk{i}", 1) for i in range(1000)])
        out = speaker_grouped_split(rows, ratios=(0.8, 0.1, 0.1), seed=13)

        counts = {"train": 0, "val": 0, "test": 0}
        for r in out:
            counts[r["split"]] += 1

        self.assertEqual(sum(counts.values()), 1000)
        # generous tolerance: within 5% of the dataset of each target
        self.assertAlmostEqual(counts["train"], 800, delta=50)
        self.assertAlmostEqual(counts["val"], 100, delta=50)
        self.assertAlmostEqual(counts["test"], 100, delta=50)

    def test_all_clips_accounted_for(self):
        rows = make_rows([("a", 3), ("b", 2), ("c", 5)])
        out = speaker_grouped_split(rows, seed=13)
        self.assertEqual(len(out), 10)


# --------------------------------------------------------------------------- #
# auto_pacing
# --------------------------------------------------------------------------- #

class TestAutoPacing(unittest.TestCase):
    def test_returns_int(self):
        self.assertIsInstance(auto_pacing(150), int)

    def test_band_5(self):
        # 5 if 130 <= wpm <= 165
        for wpm in (130, 165, 140, 150):
            self.assertEqual(auto_pacing(wpm), 5, f"wpm={wpm}")

    def test_band_4(self):
        # 4 if 120 <= wpm < 130 or 165 < wpm <= 180
        for wpm in (120, 129, 166, 180):
            self.assertEqual(auto_pacing(wpm), 4, f"wpm={wpm}")

    def test_band_3(self):
        # 3 if 110 <= wpm < 120 or 180 < wpm <= 195
        for wpm in (110, 119, 181, 195):
            self.assertEqual(auto_pacing(wpm), 3, f"wpm={wpm}")

    def test_band_2(self):
        # 2 if 100 <= wpm < 110 or 195 < wpm <= 210
        for wpm in (100, 109, 196, 210):
            self.assertEqual(auto_pacing(wpm), 2, f"wpm={wpm}")

    def test_band_1(self):
        # else 1
        for wpm in (99, 211, 0, 300):
            self.assertEqual(auto_pacing(wpm), 1, f"wpm={wpm}")


# --------------------------------------------------------------------------- #
# auto_fluency
# --------------------------------------------------------------------------- #

class TestAutoFluency(unittest.TestCase):
    def test_returns_int(self):
        self.assertIsInstance(auto_fluency(0.0), int)

    def test_band_5(self):
        # 5 if rate < 1
        for rate in (0.0, 0.99):
            self.assertEqual(auto_fluency(rate), 5, f"rate={rate}")

    def test_band_4(self):
        # 4 if rate < 2
        for rate in (1.0, 1.99):
            self.assertEqual(auto_fluency(rate), 4, f"rate={rate}")

    def test_band_3(self):
        # 3 if rate < 4
        for rate in (2.0, 3.99):
            self.assertEqual(auto_fluency(rate), 3, f"rate={rate}")

    def test_band_2(self):
        # 2 if rate < 6
        for rate in (4.0, 5.99):
            self.assertEqual(auto_fluency(rate), 2, f"rate={rate}")

    def test_band_1(self):
        # else 1
        for rate in (6.0, 10.0):
            self.assertEqual(auto_fluency(rate), 1, f"rate={rate}")


if __name__ == "__main__":
    unittest.main()
