import pandas as pd
import numpy as np
import json
import os

base = "/root/vocalset_pilot/raw/annotated/Annotated VocalSet"

print("=" * 60)
print("P0 AUDIT: Annotated VocalSet")
print("=" * 60)

# Load extended 1 (most complete, includes transitions)
df = pd.read_csv(f"{base}/extended 1/all files.csv", index_col=False)
df.columns = df.columns.str.strip()

print(f"\n[1] DIMENSIONS")
print(f"  rows (note-level): {len(df)}")
print(f"  unique files: {df['File Name'].nunique()}")
print(f"  singers: {df['Singer Name'].nunique()} -> {sorted(df['Singer Name'].unique())}")
print(f"  techniques: {df['Technique'].nunique()} -> {sorted(df['Technique'].dropna().astype(str).unique())}")
print(f"  music types: {df['Music Type'].nunique()} -> {sorted(df['Music Type'].dropna().astype(str).unique())}")
print(f"  vowels: {sorted(df['Vowel'].dropna().astype(str).unique())}")
print(f"  genders: {df['Gender'].value_counts().to_dict()}")

print(f"\n[2] NOTE TYPE DISTRIBUTION")
print(df["Type"].value_counts().to_string())

print(f"\n[3] TECHNIQUE x SINGER CROSS-TAB (file counts)")
xtab = df.groupby(["Technique", "Singer Name"])["File Name"].nunique().unstack(fill_value=0)
print(f"  techniques: {len(xtab)} rows, singers: {len(xtab.columns)} cols")
print(f"  files per technique (mean): {xtab.sum(axis=1).mean():.1f}")
print(f"  files per singer (mean): {xtab.sum(axis=0).mean():.1f}")
print(f"  total unique files: {xtab.values.sum()}")

print(f"\n[4] FILE NAME PATTERN ANALYSIS")
sample_names = df["File Name"].unique()[:20]
for n in sample_names[:10]:
    print(f"  {n}")

print(f"\n[5] DURATION STATISTICS (seconds, note-level)")
dur = df["Duration"].dropna()
print(f"  count: {len(dur)}")
print(f"  mean: {dur.mean():.4f}")
print(f"  median: {dur.median():.4f}")
print(f"  std: {dur.std():.4f}")
print(f"  min: {dur.min():.4f}")
print(f"  max: {dur.max():.4f}")
print(f"  total duration (hours): {dur.sum()/3600:.2f}")

print(f"\n[6] F0 STATISTICS (Sound notes only)")
sound = df[df["Type"] == "Sound"]
f0_avg = sound["Average F0"].dropna()
print(f"  sound notes: {len(sound)}")
print(f"  F0 mean: {f0_avg.mean():.2f} Hz")
print(f"  F0 median: {f0_avg.median():.2f} Hz")
print(f"  F0 range: {f0_avg.min():.2f} - {f0_avg.max():.2f} Hz")
print(f"  F0 std (mean of per-note std): {sound['Standard deviation F0'].mean():.4f}")

print(f"\n[7] GROUND TRUTH NOTE ANALYSIS")
gt_notes = sound[sound["Ground truth Note name"].notna()]
print(f"  notes with GT name: {len(gt_notes)}")
print(f"  GT note names (top 20): {gt_notes['Ground truth Note name'].value_counts().head(20).to_dict()}")
gt_midi = sound["Ground Truth MIDI code"].dropna()
print(f"  GT MIDI range: {gt_midi.min():.1f} - {gt_midi.max():.1f}")

print(f"\n[8] ESTIMATED vs GROUND TRUTH MIDI")
both = sound[sound["Estimated MIDI code"].notna() & sound["Ground Truth MIDI code"].notna()]
diff = (both["Estimated MIDI code"] - both["Ground Truth MIDI code"]).abs()
print(f"  notes with both: {len(both)}")
print(f"  mean abs diff (semitones): {diff.mean():.4f}")
print(f"  median abs diff: {diff.median():.4f}")
print(f"  exact matches (0 semitones): {(diff < 0.5).sum()} ({(diff < 0.5).mean()*100:.1f}%)")
print(f"  within 1 semitone: {(diff < 1.5).sum()} ({(diff < 1.5).mean()*100:.1f}%)")
print(f"  within 2 semitones: {(diff < 2.5).sum()} ({(diff < 2.5).mean()*100:.1f}%)")

print(f"\n[9] LYRICS DISTRIBUTION")
lyrics = sound["Lyric"].dropna().astype(str)
print(f"  notes with lyrics: {len(lyrics)}")
print(f"  top 10: {lyrics.value_counts().head(10).to_dict()}")

print(f"\n[10] FILE-LEVEL SUMMARY (one row per file)")
file_summary = df.groupby("File Name").agg({
    "Singer Name": "first",
    "Technique": "first",
    "Music Type": "first",
    "Vowel": "first",
    "Gender": "first",
    "Total Duration": "first",
    "Duration": "count",
    "Type": lambda x: (x == "Sound").sum(),
}).rename(columns={"Duration": "n_notes", "Type": "n_sound_notes"})
print(f"  total files: {len(file_summary)}")
print(f"  duration mean: {file_summary['Total Duration'].mean():.4f}s")
print(f"  duration range: {file_summary['Total Duration'].min():.4f} - {file_summary['Total Duration'].max():.4f}s")
print(f"  total audio duration: {file_summary['Total Duration'].sum()/3600:.2f}h")
print(f"  notes per file (mean): {file_summary['n_notes'].mean():.1f}")

print(f"\n[11] TECHNIQUE DISTRIBUTION (file-level)")
print(file_summary.groupby("Technique").agg(
    n_files=("Total Duration", "count"),
    mean_dur=("Total Duration", "mean"),
    total_dur_h=("Total Duration", lambda x: x.sum()/3600)
).to_string())

print(f"\n[12] SINGER DISTRIBUTION (file-level)")
print(file_summary.groupby("Singer Name").agg(
    n_files=("Total Duration", "count"),
    mean_dur=("Total Duration", "mean"),
    total_dur_h=("Total Duration", lambda x: x.sum()/3600)
).to_string())

print(f"\n[13] DIRECTORY STRUCTURE")
for d in sorted(os.listdir(base)):
    full = os.path.join(base, d)
    if os.path.isdir(full):
        n = sum(1 for _ in os.walk(full) for __ in _[2])
        print(f"  {d}/ ({n} files)")
    else:
        sz = os.path.getsize(full)
        print(f"  {d} ({sz/1024:.0f} KB)")

print(f"\n[14] COMPARISON: extended 1-4")
for i in [1,2,3,4]:
    d = pd.read_csv(f"{base}/extended {i}/all files.csv", index_col=False)
    d.columns = d.columns.str.strip()
    sound_only = d[d["Type"] == "Sound"]
    gt_coverage = sound_only["Ground truth Note name"].notna().mean()
    est_coverage = sound_only["Estimated MIDI code"].notna().mean()
    print(f"  extended {i}: rows={len(d)} files={d['File Name'].nunique()} "
          f"sound={len(sound_only)} gt_coverage={gt_coverage:.3f} est_coverage={est_coverage:.3f}")

print(f"\n[15] COMPARISON: raw 1-4 (frame-level CSV)")
raw_sample = pd.read_csv(f"{base}/raw 1/csv/belt/f1_arpeggios_belt_c_a.csv")
print(f"  raw 1 sample: {len(raw_sample)} frames, cols={list(raw_sample.columns)}")
print(f"  F0 range: {raw_sample.iloc[:,1].min():.2f} - {raw_sample.iloc[:,1].max():.2f}")
print(f"  Amplitude range: {raw_sample.iloc[:,2].min():.4f} - {raw_sample.iloc[:,2].max():.4f}")
onset_count = raw_sample.iloc[:,3].sum() if raw_sample.iloc[:,3].dtype == bool else (raw_sample.iloc[:,3] == True).sum()
print(f"  Onsets: {onset_count}")

print("\n" + "=" * 60)
print("P0 AUDIT COMPLETE")
print("=" * 60)
