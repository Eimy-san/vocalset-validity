import pandas as pd
import numpy as np
import scipy.io.wavfile as wavfile
import os
import sys
import subprocess
import json

audio_base = "/root/vocalset_pilot/raw/vocalset_audio"
manifest_path = "/root/vocalset_pilot/data_manifest.csv"
out_path = "/root/vocalset_pilot/spectral_features.csv"
TARGET_SR = 16000
NFFT = 1024
HOP = NFFT // 2
EPS = 1e-8

manifest = pd.read_csv(manifest_path)
print(f"Building WAV lookup for {len(manifest)} files...", flush=True)
result = subprocess.run(
    ["find", audio_base, "-name", "*.wav", "-type", "f"],
    capture_output=True, text=True
)
wav_lookup = {}
for line in result.stdout.strip().split("\n"):
    if not line:
        continue
    fname = os.path.basename(line).replace(".wav", "")
    wav_lookup[fname] = line
print(f"WAV lookup: {len(wav_lookup)} files", flush=True)

def hann(n):
    if n <= 1:
        return np.ones(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))

def downsample(audio, sr_orig, target_sr):
    if sr_orig == target_sr:
        return audio
    ratio = sr_orig / target_sr
    n_out = int(len(audio) / ratio)
    idx = np.linspace(0, len(audio) - 1, n_out).astype(int)
    return audio[idx]

def compute_spectra(x, n=NFFT, hop=HOP):
    if len(x) < n:
        w = hann(max(len(x), 2))[:len(x)]
        return np.abs(np.fft.rfft(x * w, n=n))
    starts = np.arange(0, max(len(x) - n + 1, 1), hop)
    frames = np.array([x[i:i + n] * hann(n) for i in starts])
    return np.abs(np.fft.rfft(frames, axis=-1))

def extract_spectral(audio, sr):
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    audio = downsample(audio, sr, TARGET_SR)
    sr = TARGET_SR

    rms = float(np.sqrt(np.mean(audio * audio)))
    loudness_db = float(20.0 * np.log10(rms + EPS))
    duration_s = float(len(audio) / sr)

    S = compute_spectra(audio)
    if S.ndim == 1:
        S = S.reshape(1, -1)
    f = np.arange(S.shape[-1]) * (sr / NFFT)

    db = 20.0 * np.log10(S + EPS)
    low = np.where(f <= 2000)[0]
    high = np.where((f > 2000) & (f <= 4000))[0]
    if len(low) > 0 and len(high) > 0:
        spr_frames = db[:, high].max(axis=1) - db[:, low].max(axis=1)
        spr_db = float(np.median(spr_frames))
        spr_mean_db = float(np.mean(spr_frames))
    else:
        spr_db = 0.0
        spr_mean_db = 0.0

    s_mean = S.mean(axis=0) + EPS
    def band_e(lo, hi):
        mask = (f >= lo) & (f < hi)
        return float(np.sum(S[:, mask] ** 2)) if mask.sum() > 0 else 0.0
    e_low = band_e(0, 2000)
    e_high = band_e(2000, 4000)
    e_hf = band_e(4000, sr / 2)
    e_all = band_e(0, sr / 2)
    band_ratio = float(10.0 * np.log10(e_high / max(e_low, EPS)))
    hf_ratio = float(e_hf / max(e_all, EPS))

    sm = s_mean.mean()
    flatness = float(np.exp(np.mean(np.log(s_mean)) - np.log(sm))) if sm > 0 else 0.0
    zcr = float(np.mean(audio[:-1] * audio[1:] < 0))
    centroid_hz = float(np.sum(f * s_mean) / max(np.sum(s_mean), EPS))

    lag_lo = max(int(sr / 800.0), 2)
    lag_hi = min(int(sr / 70.0), NFFT - 1)
    hnr_vals = []
    f0_vals = []
    n_frames = min(S.shape[0], 500)
    for i in range(n_frames):
        frame = audio[i * HOP: i * HOP + NFFT] * hann(NFFT) if i * HOP + NFFT <= len(audio) else None
        if frame is None or len(frame) < NFFT:
            continue
        e = float(np.sum(frame * frame))
        if e <= EPS:
            f0_vals.append(np.nan)
            hnr_vals.append(0.0)
            continue
        ac = np.fft.ifft(np.abs(np.fft.fft(frame)) ** 2)[:len(frame)].real
        r = ac[lag_lo:lag_hi].max() / e
        r = max(min(r, 1 - 1e-6), 1e-6)
        hnr_vals.append(r)
        k = lag_lo + int(np.argmax(ac[lag_lo:lag_hi]))
        if ac[k] / e > 0.15:
            f0_vals.append(float(sr / k))
        else:
            f0_vals.append(np.nan)

    hnr_proxy = float(10.0 * np.log10(np.mean(hnr_vals) / max(1 - np.mean(hnr_vals), EPS))) if hnr_vals else 0.0
    f0_arr = np.array(f0_vals)
    f0_valid = f0_arr[~np.isnan(f0_arr)]

    jitter = 0.0
    vib_rate = 0.0
    vib_extent = 0.0
    if len(f0_valid) > 20:
        jitter = float(np.median(np.abs(np.diff(f0_valid)) / (f0_valid[1:] + EPS)))
        rel = f0_valid - np.median(f0_valid)
        rel = rel - rel.mean()
        mod = np.abs(np.fft.rfft(rel))
        frame_rate = sr / HOP
        freqs_mod = np.arange(len(mod)) * (frame_rate / max(len(rel), 2))
        band = (freqs_mod >= 0.5) & (freqs_mod <= 10.0)
        if band.sum() > 0:
            vib_rate = float(freqs_mod[band][int(np.argmax(mod[band]))])
            vib_extent = float(np.max(rel) - np.min(rel))

    return {
        "duration_s": duration_s,
        "loudness_db": loudness_db,
        "spr_db": spr_db,
        "spr_mean_db": spr_mean_db,
        "hnr_proxy_db": hnr_proxy,
        "vib_rate": vib_rate,
        "vib_extent": vib_extent,
        "jitter_local": jitter,
        "band_ratio_spr_d": band_ratio,
        "hf_ratio": hf_ratio,
        "flatness": flatness,
        "zcr": zcr,
        "centroid_hz": centroid_hz,
    }

results = []
errors = 0
for idx, row in manifest.iterrows():
    fname = row["file_name"]
    wav_path = wav_lookup.get(fname)
    if wav_path is None:
        errors += 1
        continue
    try:
        sr, audio = wavfile.read(wav_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float64)
        feats = extract_spectral(audio, sr)
        feats["file_name"] = fname
        feats["singer_id"] = row["singer_id"]
        feats["technique"] = row["technique"]
        feats["gender"] = row["gender"]
        feats["music_type"] = row["music_type"]
        feats["vowel"] = row["vowel"]
        feats["samplerate_hz"] = sr
        results.append(feats)
    except Exception as e:
        sys.stderr.write(f"ERROR {fname}: {e}\n")
        errors += 1

    if (idx + 1) % 100 == 0:
        print(f"  processed {idx+1}/{len(manifest)}, errors={errors}", flush=True)

feat_df = pd.DataFrame(results)
feat_df.to_csv(out_path, index=False)
print(f"\nDone: {len(feat_df)} files, {len(feat_df.columns)} features, {errors} errors", flush=True)
print(f"Saved to {out_path}", flush=True)
