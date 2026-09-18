import pandas as pd
import numpy as np
import os
import sys
import subprocess

base = "/root/vocalset_pilot/raw/annotated/Annotated VocalSet"
manifest_path = "/root/vocalset_pilot/data_manifest.csv"
out_path = "/root/vocalset_pilot/f0_features.csv"

manifest = pd.read_csv(manifest_path)
print(f"Building path lookup for {len(manifest)} files...")

result = subprocess.run(
    ["find", f"{base}/raw 1/csv", "-name", "*.csv", "-type", "f"],
    capture_output=True, text=True
)
path_lookup = {}
for line in result.stdout.strip().split("\n"):
    fname = os.path.basename(line).replace(".csv", "")
    path_lookup[fname] = line

print(f"Lookup: {len(path_lookup)} files found")

EPS = 1e-8

def extract_f0_features(f0, amp, time_col):
    f0 = np.array(f0, dtype=float)
    amp = np.array(amp, dtype=float)
    t = np.array(time_col, dtype=float)
    nz = f0 > 0
    f0nz = f0[nz]
    ampnz = amp[nz]
    tnz = t[nz]

    if len(f0nz) < 5:
        return None

    dt = np.median(np.diff(t)) if len(t) > 1 else 0.01161
    fs = 1.0 / max(dt, EPS)

    f0_mean = float(np.mean(f0nz))
    f0_median = float(np.median(f0nz))
    f0_std = float(np.std(f0nz))
    f0_min = float(np.min(f0nz))
    f0_max = float(np.max(f0nz))
    f0_range = f0_max - f0_min
    f0_iqr = float(np.percentile(f0nz, 75) - np.percentile(f0nz, 25))

    f0_cent = float(np.median(f0nz))
    rel = (f0nz - f0_cent) / (f0_cent + EPS)
    rel_d = np.diff(rel)
    jitter_local = float(np.median(np.abs(rel_d) / (np.abs(rel[1:]) + EPS))) if len(rel) > 2 else 0.0
    jitter_rap = float(np.mean(np.abs(rel_d) / (np.abs(rel[1:]) + EPS))) if len(rel) > 2 else 0.0

    vib_rate = 0.0
    vib_extent = 0.0
    if len(f0nz) > 20:
        rel2 = f0nz - np.median(f0nz)
        rel2 = rel2 - rel2.mean()
        mod = np.abs(np.fft.rfft(rel2))
        freqs = np.arange(len(mod)) * (fs / max(len(rel2), 2))
        band = (freqs >= 0.5) & (freqs <= 10.0)
        if band.sum() > 0:
            mod_band = mod[band]
            freq_band = freqs[band]
            vib_rate = float(freq_band[int(np.argmax(mod_band))])
            vib_extent = float(np.max(rel2) - np.min(rel2))

    amp_mean = float(np.mean(ampnz))
    amp_std = float(np.std(ampnz))
    amp_range = float(np.max(ampnz) - np.min(ampnz))
    amp_cv = float(amp_std / (amp_mean + EPS))

    tremolo_rate = 0.0
    if len(ampnz) > 20:
        amp_rel = ampnz - ampnz.mean()
        mod_a = np.abs(np.fft.rfft(amp_rel))
        freqs_a = np.arange(len(mod_a)) * (fs / max(len(amp_rel), 2))
        band_a = (freqs_a >= 2.0) & (freqs_a <= 10.0)
        if band_a.sum() > 0:
            tremolo_rate = float(freqs_a[band_a][int(np.argmax(mod_a[band_a]))])

    n_voiced = int(nz.sum())
    n_unvoiced = int((~nz).sum())
    voicing_ratio = float(n_voiced / max(len(f0), 1))

    contour_slope = 0.0
    if len(tnz) > 2:
        contour_slope = float(np.polyfit(tnz, f0nz, 1)[0])

    seg = np.where(np.diff(f0nz) != 0)[0]
    n_direction_changes = 0
    if len(seg) > 2:
        diffs = np.diff(f0nz[seg])
        n_direction_changes = int(np.sum(np.diff(np.sign(diffs)) != 0))

    return {
        "f0_mean": f0_mean,
        "f0_median": f0_median,
        "f0_std": f0_std,
        "f0_min": f0_min,
        "f0_max": f0_max,
        "f0_range": f0_range,
        "f0_iqr": f0_iqr,
        "jitter_local": jitter_local,
        "jitter_rap": jitter_rap,
        "vib_rate": vib_rate,
        "vib_extent": vib_extent,
        "amp_mean": amp_mean,
        "amp_std": amp_std,
        "amp_range": amp_range,
        "amp_cv": amp_cv,
        "tremolo_rate": tremolo_rate,
        "voicing_ratio": voicing_ratio,
        "contour_slope": contour_slope,
        "n_direction_changes": n_direction_changes,
        "n_frames": len(f0),
        "n_voiced_frames": n_voiced,
    }

results = []
errors = 0
for idx, row in manifest.iterrows():
    fname = row["file_name"]
    raw_path = path_lookup.get(fname)
    if raw_path is None:
        errors += 1
        continue
    try:
        d = pd.read_csv(raw_path, index_col=False)
        d.columns = d.columns.str.strip()
        feats = extract_f0_features(d["F0"], d["Amplitude"], d["Time (second)"])
        if feats is None:
            errors += 1
            continue
        feats["file_name"] = fname
        feats["singer_id"] = row["singer_id"]
        feats["technique"] = row["technique"]
        feats["music_type"] = row["music_type"]
        feats["vowel"] = row["vowel"]
        feats["gender"] = row["gender"]
        feats["total_duration_s"] = row["total_duration_s"]
        results.append(feats)
    except Exception as e:
        sys.stderr.write(f"ERROR {fname}: {e}\n")
        errors += 1

    if (idx + 1) % 500 == 0:
        print(f"  processed {idx+1}/{len(manifest)}, errors={errors}")

feat_df = pd.DataFrame(results)
feat_df.to_csv(out_path, index=False)
print(f"\nDone: {len(feat_df)} files, {len(feat_df.columns)} features, {errors} errors")
print(f"Saved to {out_path}")
