"""
auto_label_and_export.py

Single-script workflow:
 - For Sentence 1..N folders under a root path, find the main sentence WAV (largest .wav).
 - Split sentence audio into non-silent segments (candidate syllables) using librosa.effects.split.
 - For each segment:
     - compute a pitch contour (librosa.yin),
     - compute simple statistics (median F0, slope of F0 vs time),
     - decide a tone digit: 1=falling/low, 2=flat/neutral, 3=rising/high using slope thresholds,
     - decide a "long vowel" if segment duration > DURATION_THRESHOLD (heuristic), and double the vowel letter in the base label.
 - Compose an automatic label using a per-sentence suggestion list (for Sentences 1..15 provided).
 - Run in interactive mode (default): play chunk, show suggested label, let you accept or edit it.
   Or run in fully automatic mode with --auto.
 - Write Sentence X/TextGrid and export labeled WAV files to Sentence X/extracted_labels/<Label>.wav

Caveats & tuning:
 - Tone detection uses slope of F0; adjust SLOPE_THRESH_POS and SLOPE_THRESH_NEG if necessary.
 - Long vowel detection uses duration; adjust LONG_DUR_RATIO or MIN_LONG_MS for your data.
 - Always verify results (open TextGrid + WAV in Praat).

Usage:
  python auto_label_and_export.py <root_folder> [--auto] [--from N] [--to M]

"""

import os
import sys
import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
import librosa.display
import sounddevice as sd
from scipy import stats

# ---------------------------
# USER-TUNABLE PARAMETERS
# ---------------------------
# pitch / f0 analysis
F0_MIN = 70.0     # Hz - minimum fundamental freq to look for (lower for male voices)
F0_MAX = 600.0    # Hz - maximum fundamental
FRAME_LENGTH = 2048
HOP_LENGTH = 256

# slope thresholds (Hz per second) for classifying rising vs falling vs flat
SLOPE_THRESH_POS = 20.0   # if slope > this -> rising -> tone 3
SLOPE_THRESH_NEG = -20.0  # if slope < this -> falling -> tone 1
# fallback to mid tone 2 if slope in between

# long vowel detection
MIN_LONG_MS = 140        # minimum absolute ms to consider "long vowel" at all
LONG_DUR_RATIO = 1.6     # if chunk duration > mean_vowel_duration * this -> mark long

# silence-splitting / chunking
TOP_DB = 28              # librosa.effects.split's top_db (smaller -> more non-silent)
MIN_CHUNK_MS = 30        # ignore segments shorter than this
PAD_MS = 8               # padding added to start/end of each chunk in ms

# playback volume multiplier (interactive)
PLAYBACK_GAIN = 1.0

# default sampling rate for loading (None uses file sr)
SR = None

# Whether to automatically accept empty pitch (NaN) as mid tone
DEFAULT_TONE_FOR_NO_PITCH = 2
# ---------------------------


# ---------------------------
# SUGGESTED BASE LABELS (Sentences 1..15)
# This mapping is taken from your "Partie II" example for Sentences 1..15.
# These are orthographic syllable suggestions without tone digits.
# If the number of detected chunks differs from the suggestion length,
# the script will place suggestions in order as far as possible and fallback to chunkNNN names.
# ---------------------------
SENTENCE_SUGGESTIONS = {
    1:  ["Ra","wa","yee","lam","ti","aad","sa","yi","wusg","zaa","me","zaa","bre"],
    2:  ["A","wa","ta","zaabr","la","yi","be","oo","go","beoo"],
    3:  ["Vi","uu","gu","Viuu","zom","ba","ad","ga"],
    4:  ["Ra","weng","kan","ga","nim","baan","zo","ee","ra","ya","wus","go"],
    5:  ["Bi","rib","la","wu","ga","sag","ba","ti","saa","me"],
    6:  ["Mam","pa","ga","nug","bing","paa","la","n","lui","rab","yo","aab","len","yoaab"],
    7:  ["Ra","kaagr","n","be","zak","kan","ga","pu","ga"],
    8:  ["Mi","nisr","kud","ga","yaa","bu","saan","ga"],
    9:  ["Fo","nen","ge","wa","sid","leb","ga","nif","saag","re"],
    10: ["Log","to","ra","ti","pa","gui","ren","ga","bii","ga"],
    11: ["Kam","ba","ku","ra","yuug","n","dat","n","wa","be"],
    12: ["Pug","yaan","ga","ree","ga","puus","ma","n","ye","ti","eyyn"],
    13: ["Si","poal","gan","wa","ka","ta","la","vun","nun","vuug","rum","mam","gey","wan"],
    14: ["Fu","yor","ga","yaa","mi","uu","gi","miuu","gu"],
    15: ["Bang","boe","n","be","tan","ga","see","ga"]
}
# ---------------------------


# ---------------------------
# Helper functions
# ---------------------------
def find_main_wav(folder_path):
    """
    Choose the largest .wav file in folder_path as the main sentence recording.
    Returns full path or None.
    """
    candidates = [p for p in os.listdir(folder_path) if p.lower().endswith(".wav")]
    if not candidates:
        return None
    # pick largest by file size (most likely the full-sentence recording)
    candidates.sort(key=lambda fn: os.path.getsize(os.path.join(folder_path, fn)), reverse=True)
    return os.path.join(folder_path, candidates[0])

def load_audio(path):
    """
    Load audio with librosa (returns y, sr) using librosa.load which normalizes to float32 -1..1.
    """
    y, sr = librosa.load(path, sr=SR, mono=True)
    return y, sr

def split_nonsilent(y, sr):
    """
    Use librosa.effects.split to obtain non-silent intervals (in samples).
    Apply top_db and minimum duration filtering.
    Returns list of (start_sec, end_sec) intervals.
    """
    intervals = librosa.effects.split(y, top_db=TOP_DB, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)
    rows = []
    for s, e in intervals:
        s_ms = int(1000.0 * s / sr)
        e_ms = int(1000.0 * e / sr)
        # skip tiny
        if (e_ms - s_ms) < MIN_CHUNK_MS:
            continue
        # add padding
        s2 = max(0, s_ms - PAD_MS)
        e2 = min(int(1000.0 * len(y) / sr), e_ms + PAD_MS)
        rows.append((s2 / 1000.0, e2 / 1000.0))
    # if nothing detected, fallback to whole file
    if not rows:
        rows = [(0.0, len(y) / sr)]
    return rows

def extract_segment(y, sr, start_s, end_s):
    """
    Return numpy array for y[start:end]
    """
    s = int(round(start_s * sr))
    e = int(round(end_s * sr))
    return y[s:e]

def compute_f0_and_stats(y_seg, sr):
    """
    Compute f0 contour for the segment using librosa.yin:
      - returns a dict with median_f0, mean_f0, slope (Hz/sec), num_frames, times array, f0 array
    If pitch detection fails, we return NaNs.
    """
    # convert to float64 for librosa.yin stability
    y_seg = y_seg.astype(np.float32)
    duration = len(y_seg) / sr
    if len(y_seg) < 4 * HOP_LENGTH:  # too short to reliably compute f0
        return {"median_f0": np.nan, "mean_f0": np.nan, "slope": 0.0, "times": np.array([]), "f0": np.array([])}
    try:
        # librosa.yin returns f0 per frame; we set fmin/fmax from constants
        f0 = librosa.yin(y_seg, fmin=F0_MIN, fmax=F0_MAX, sr=sr,
                         frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)
    except Exception as e:
        # if yin fails, return NaNs
        return {"median_f0": np.nan, "mean_f0": np.nan, "slope": 0.0, "times": np.array([]), "f0": np.array([])}
    # times for each f0 frame
    n_frames = len(f0)
    times = (np.arange(n_frames) * HOP_LENGTH) / float(sr)
    # f0 contains np.nan where unvoiced; keep only voiced frames
    voiced_idx = ~np.isnan(f0)
    if voiced_idx.sum() < 3:
        return {"median_f0": np.nan, "mean_f0": np.nan, "slope": 0.0, "times": times, "f0": f0}
    f0_voiced = f0[voiced_idx]
    t_voiced = times[voiced_idx]
    # robust statistics
    median_f0 = float(np.median(f0_voiced))
    mean_f0 = float(np.mean(f0_voiced))
    # slope estimate in Hz per second via linear regression of f0 vs time
    slope, intercept, r_value, p_value, std_err = stats.linregress(t_voiced, f0_voiced)
    return {"median_f0": median_f0, "mean_f0": mean_f0, "slope": float(slope), "times": times, "f0": f0}

def decide_tone_from_slope(slope_hz_per_s):
    """
    Decide tone digit from slope:
     - slope > SLOPE_THRESH_POS  => high tone -> 3
     - slope < SLOPE_THRESH_NEG  => low tone  -> 1
     - else -> mid/neutral -> 2
    """
    if np.isnan(slope_hz_per_s):
        return DEFAULT_TONE_FOR_NO_PITCH
    if slope_hz_per_s > SLOPE_THRESH_POS:
        return 3
    if slope_hz_per_s < SLOPE_THRESH_NEG:
        return 1
    return 2

def detect_long_vowel(duration_s, typical_mean_short_s=0.09):
    """
    Heuristic: if duration_s > max(MIN_LONG_MS/1000, typical_mean_short_s * LONG_DUR_RATIO), consider long.
    typical_mean_short_s default 90 ms; adjust per your language data.
    """
    threshold = max(MIN_LONG_MS / 1000.0, typical_mean_short_s * LONG_DUR_RATIO)
    return duration_s > threshold

def double_primary_vowel_in_label(base_label):
    """
    Given a base label like 'Ra' or 'mi', attempt to double its primary vowel.
    Approach:
      - find first vowel in [a e i o u] (case-insensitive) and double it.
      - if already double, leave unchanged.
    This is a heuristic for your orthography where doubling vowel indicates long vowel.
    """
    vowels = "aeiouAEIOU"
    s = base_label
    for idx, ch in enumerate(s):
        if ch in vowels:
            # if next char is same vowel already doubled, return original
            if idx + 1 < len(s) and s[idx + 1] == ch:
                return s
            # insert another vowel after this one
            return s[:idx+1] + ch + s[idx+1:]
    # if no vowel found, return original
    return s

def safe_label(base, tone_digit, long_vowel=False):
    """
    Compose label string from base and tone digit, applying long vowel doubling if detected.
    """
    b = base
    if long_vowel:
        b = double_primary_vowel_in_label(b)
    return f"{b}{tone_digit}"

def play_audio_array(y, sr):
    """
    Play a numpy array (float32) using sounddevice; scaled by PLAYBACK_GAIN.
    Blocks until playback finishes.
    """
    try:
        # sounddevice expects float32 between -1 and 1
        sd.play((y * PLAYBACK_GAIN).astype(np.float32), samplerate=sr)
        sd.wait()
    except Exception as e:
        print("[WARN] playback failed:", e)

def write_textgrid(path, tier_name, intervals, total_duration):
    """
    Write a minimal Praat TextGrid (long text format) containing a single IntervalTier.
    intervals: list of (xmin, xmax, text) in seconds
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write('File type = "ooTextFile"\n')
        f.write('Object class = "TextGrid"\n\n')
        f.write(f'xmin = 0\nxmax = {total_duration:.6f}\n')
        f.write('tiers? <exists>\n')
        f.write('size = 1\n')
        f.write('item []:\n')
        f.write('    item [1]:\n')
        f.write('        class = "IntervalTier"\n')
        f.write(f'        name = "{tier_name}"\n')
        f.write('        xmin = 0\n')
        f.write(f'        xmax = {total_duration:.6f}\n')
        f.write(f'        intervals: size = {len(intervals)}\n')
        for i, (xmin, xmax, txt) in enumerate(intervals, start=1):
            safe_txt = txt.replace('"', "'")
            f.write(f'        intervals [{i}]:\n')
            f.write(f'            xmin = {xmin:.6f}\n')
            f.write(f'            xmax = {xmax:.6f}\n')
            f.write(f'            text = "{safe_txt}"\n')

# ---------------------------
# Main processing per sentence
# ---------------------------
def process_sentence_folder(folder_path, sentence_idx=None, auto_mode=False, verbose=True):
    """
    Main driver for one sentence folder.
    - Finds main wav, splits into chunks, computes pitch+duration heuristics
    - Suggests labels (using SENTENCE_SUGGESTIONS when available)
    - Interactively (or automatically) confirms/edits each label
    - Writes TextGrid and exports labeled WAVs to extracted_labels/
    """
    wav_path = find_main_wav(folder_path)
    if wav_path is None:
        if verbose:
            print(f"[SKIP] No WAV found in {folder_path}")
        return

    if verbose:
        print(f"[INFO] Processing {wav_path}")

    y, sr = load_audio(wav_path)
    total_dur = len(y) / float(sr)
    intervals = split_nonsilent(y, sr)  # list of (start_s, end_s)
    if verbose:
        print(f"  detected {len(intervals)} chunks (non-silent intervals)")

    # suggestion base labels for this sentence (if available)
    base_suggestions = None
    if sentence_idx is not None and sentence_idx in SENTENCE_SUGGESTIONS:
        base_suggestions = SENTENCE_SUGGESTIONS[sentence_idx]

    # compute a typical short-vowel duration estimate (median of all chunk durations)
    durations = [e - s for (s, e) in intervals]
    if durations:
        median_chunk = float(np.median(durations))
    else:
        median_chunk = 0.09  # fallback

    # storage for final intervals with labels
    labeled_intervals = []

    # prepare output dir for labeled wavs
    out_dir = os.path.join(folder_path, "extracted_labels")
    os.makedirs(out_dir, exist_ok=True)

    # iterate chunks
    for idx, (s, e) in enumerate(intervals, start=1):
        seg = extract_segment(y, sr, s, e)
        seg_dur = e - s

        # compute pitch stats
        stats_dict = compute_f0_and_stats(seg, sr)
        slope = stats_dict.get("slope", 0.0)
        median_f0 = stats_dict.get("median_f0", np.nan)

        # decide tone digit
        tone_digit = decide_tone_from_slope(slope)

        # detect long vowel by duration heuristic
        is_long = detect_long_vowel(seg_dur, typical_mean_short_s=median_chunk)

        # base label from suggestions if available, else chunkNNN
        if base_suggestions and (idx - 1) < len(base_suggestions):
            base = base_suggestions[idx - 1]
        else:
            base = f"chunk{idx:03d}"

        auto_label = safe_label(base, tone_digit, long_vowel=is_long)

        # interactive acceptance (unless auto_mode)
        final_label = auto_label
        if not auto_mode:
            # print information and play
            print(f"\nChunk {idx:03d} [{s:.3f}-{e:.3f} s] dur={seg_dur*1000:.0f}ms  medianF0={median_f0:.1f}Hz slope={slope:.1f}Hz/s")
            print(f"  suggestion: {auto_label}  (base={base}, long={is_long}, tone={tone_digit})")
            # play the short audio
            try:
                play_audio_array(seg, sr)
            except Exception as ex:
                print("[WARN] playback error:", ex)
            # prompt user to accept or edit
            user = input("Enter label to accept/overwrite (empty=accept) or 's' to skip this chunk: ").strip()
            if user.lower() == 's':
                print("  -> skipped (no label)")
                final_label = ""
            elif user != "":
                final_label = user
            else:
                final_label = auto_label
        else:
            # auto mode, just print a small trace when verbose
            if verbose:
                print(f"  auto-labelled: {auto_label}")

        # store interval and export wav if label not empty
        if final_label:
            labeled_intervals.append((s, e, final_label))
            # export wav for the label (safe filename)
            safe_fn = "".join(c if (c.isalnum() or c in "_-") else "_" for c in final_label) + ".wav"
            out_path = os.path.join(out_dir, safe_fn)
            # convert segment to float32 and write using soundfile
            seg_float32 = seg.astype(np.float32)
            sf.write(out_path, seg_float32, samplerate=sr, subtype="PCM_16")
        else:
            # keep empty label intervals too (so TextGrid aligns)
            labeled_intervals.append((s, e, ""))

    # Write TextGrid for the sentence (base name = main wav base)
    base = os.path.splitext(os.path.basename(wav_path))[0]
    tg_path = os.path.join(folder_path, base + ".TextGrid")
    write_textgrid(tg_path, "syllables", labeled_intervals, total_dur)
    if verbose:
        print(f"[OK] Wrote TextGrid: {tg_path}")
        print(f"[OK] Exported labeled WAVs into: {out_dir}")


# ---------------------------
# CLI entry point
# ---------------------------
def main():
    ap = argparse.ArgumentParser(description="Auto-split, auto-label (heuristic tone), interactive verify, export TextGrid & WAVs.")
    ap.add_argument("root", help="Root folder that contains 'Sentence 1'..folders")
    ap.add_argument("--auto", action="store_true", help="Run fully automatic (no playback / no prompts).")
    ap.add_argument("--from", dest="from_idx", type=int, default=1, help="First sentence index to process (default 1)")
    ap.add_argument("--to", dest="to_idx", type=int, default=15, help="Last sentence index to process (default 15)")
    args = ap.parse_args()

    root = args.root
    auto_mode = args.auto
    start_idx = args.from_idx
    end_idx = args.to_idx

    # sanity check root
    if not os.path.isdir(root):
        print("Root path not found:", root)
        sys.exit(1)

    # iterate sentence folders in the range
    for i in range(start_idx, end_idx + 1):
        folder = os.path.join(root, f"Sentence {i}")
        if not os.path.isdir(folder):
            print(f"[WARN] missing folder: {folder} -> skipping")
            continue
        try:
            process_sentence_folder(folder, sentence_idx=i, auto_mode=auto_mode, verbose=True)
        except Exception as e:
            print(f"[ERROR] while processing {folder}: {e}")
            # continue to next folder
            continue

if __name__ == "__main__":
    main()