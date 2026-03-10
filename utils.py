"""
VibeCode Desktop — Shared utilities and constants.
"""

import math
import numpy as np

# ─────────────────────────── Audio constants ───────────────────────────
SAMPLE_RATE = 44_100
HOP_SIZE = 1024  # hop for live pitch (≈23 ms at 44.1 kHz)
CREPE_STEP_SIZE = 10  # ms — CREPE default step size

# ─────────────────────────── File paths ────────────────────────────────
import os
def _get_app_dir(subfolder: str) -> str:
    base = os.path.expanduser("~/Library/Application Support/VibeCode")
    path = os.path.join(base, subfolder)
    os.makedirs(path, exist_ok=True)
    return path

DEMUCS_OUTPUT_DIR = _get_app_dir("DemucsOutput")
CACHE_DIR = _get_app_dir("Cache")

# ─────────────────────────── Note helpers ──────────────────────────────
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F",
              "F#", "G", "G#", "A", "A#", "B"]

# MIDI range we care about for display (C2 = 36 … C6 = 84)
MIDI_MIN = 36   # C2
MIDI_MAX = 84   # C6

# Accepted file extensions for drag-and-drop
ACCEPTED_EXTENSIONS = {".mp3", ".wav", ".mp4", ".m4a", ".flac", ".ogg"}


def hz_to_midi(freq: float) -> float:
    """Convert a frequency in Hz to a (fractional) MIDI note number.

    Formula: n = 12 · log₂(f / 440) + 69
    Returns NaN for non-positive frequencies.
    """
    if freq is None or freq <= 0:
        return float("nan")
    return 12.0 * math.log2(freq / 440.0) + 69.0


def midi_to_hz(midi: float) -> float:
    """Convert a MIDI note number back to Hz."""
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def midi_to_note_name(midi: float) -> str:
    """Return a human-readable note name like 'C4' for a MIDI number."""
    if math.isnan(midi):
        return "—"
    note_index = int(round(midi)) % 12
    octave = int(round(midi)) // 12 - 1
    return f"{NOTE_NAMES[note_index]}{octave}"


def is_accidental(midi: float) -> bool:
    """Return True if the MIDI note is a sharp/flat (black key)."""
    if math.isnan(midi):
        return False
    note_index = int(round(midi)) % 12
    return "#" in NOTE_NAMES[note_index]


def generate_piano_lines():
    """Yield (midi, note_name) pairs for every white-key pitch in the
    display range, used to draw horizontal reference lines on the canvas."""
    white_key_offsets = {0, 2, 4, 5, 7, 9, 11}  # C D E F G A B
    for m in range(MIDI_MIN, MIDI_MAX + 1):
        if m % 12 in white_key_offsets:
            yield m, midi_to_note_name(m)


def interpolate_melody(melody: np.ndarray, max_gap_ms: float = 200.0) -> np.ndarray:
    """Linearly interpolate short NaN gaps in the melody guide.

    Parameters
    ----------
    melody : np.ndarray, shape (N, 2)
        Columns are [time_s, midi_note].  NaN in midi_note = unvoiced.
    max_gap_ms : float
        Only fill gaps shorter than this (in ms).

    Returns
    -------
    np.ndarray, shape (N, 2)
        Same array with short NaN gaps filled via linear interpolation.
    """
    if melody is None or len(melody) == 0:
        return melody

    times = melody[:, 0].copy()
    notes = melody[:, 1].copy()
    n = len(notes)

    i = 0
    while i < n:
        if math.isnan(notes[i]):
            # Find the end of this NaN run
            j = i
            while j < n and math.isnan(notes[j]):
                j += 1

            # Check if we have valid endpoints on both sides
            if i > 0 and j < n:
                gap_ms = (times[j] - times[i - 1]) * 1000.0
                if gap_ms <= max_gap_ms:
                    # Linear interpolation
                    start_val = notes[i - 1]
                    end_val = notes[j]
                    start_t = times[i - 1]
                    end_t = times[j]
                    for k in range(i, j):
                        frac = (times[k] - start_t) / (end_t - start_t + 1e-12)
                        notes[k] = start_val + frac * (end_val - start_val)
            i = j
        else:
            i += 1

    return np.column_stack([times, notes])
