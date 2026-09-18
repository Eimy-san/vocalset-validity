import numpy as np
import json

NFFT = 1024
HOP = NFFT // 2
F0_RANGE = (70.0, 800.0)
VIB_BAND = (0.5, 10.0)
EPS = 1e-8

def hann(n):
    if n <= 1:
        return np.ones(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))

def frames(x, n, hop):
    idx = np.arange(0, max(len(x) - n + 1, 1), hop)
    return np.array([x[i:i + n] * hann(n) for i in idx]) if len(x) >= n else np.array([x * hann(max(len(x), 2))[:len(x)]])

def spectra(x, sr, n=NFFT, hop=HOP):
    fr = frames(x, n, hop)
    return np.abs(np.fft.rfft(fr, axis=-1))

def freq_bins(sr, n=NFFT):
    return np.arange(n // 2 + 1) * (sr / n)

def spr_db(x, sr):
    s = spectra(x, sr)
    db = 20.0 * np.log10(s + EPS)
    f = freq_bins(sr)
    low = np.where(f <= 2000)[0]
    high = np.where((f > 2000) & (f <= 4000))[0]
    if len(low) == 0 or len(high) == 0:
        return np.nan, np.nan
    spr_frames = db[:, high].max(axis=1) - db[:, low].max(axis=1)
    return float(np.median(spr_frames)), float(np.mean(spr_frames))

def band_energy(x, sr, f_lo, f_hi):
    s = spectra(x, sr)
    f = freq_bins(sr)
    mask = (f >= f_lo) & (f < f_hi)
    return float(np.sum(s[:, mask] ** 2))

def frame_periodicity(x, sr):
    fr = frames(x, NFFT, HOP)
    lag_lo = max(int(sr / F0_RANGE[1]), 2)
    lag_hi = min(int(sr / F0_RANGE[0]), NFFT - 1)
    out = []
    for f in fr:
        e = float(np.sum(f * f))
        if e <= EPS:
            out.append(0.0)
            continue
        a = np.fft.ifft(np.abs(np.fft.fft(f)) ** 2)[:len(f)].real
        r = a[lag_lo:lag_hi].max() / e
        out.append(float(min(max(r, 0.0), 1.0)))
    return np.array(out)

def hnr_db_proxy(x, sr):
    r = frame_periodicity(x, sr)
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return float(10.0 * np.log10(np.mean(r / (1 - r))))

def f0_series(x, sr):
    fr = frames(x, NFFT, HOP)
    lag_lo = max(int(sr / F0_RANGE[1]), 2)
    lag_hi = min(int(sr / F0_RANGE[0]), NFFT - 1)
    f0 = []
    for f in fr:
        e = float(np.sum(f * f))
        if e <= EPS:
            f0.append(np.nan)
            continue
        a = np.fft.ifft(np.abs(np.fft.fft(f)) ** 2)[:len(f)].real
        k = lag_lo + int(np.argmax(a[lag_lo:lag_hi]))
        peak = a[k] / e
        if peak < 0.15:
            f0.append(np.nan)
            continue
        f0.append(float(sr / k))
    return np.array(f0)

def vib_features(x, sr):
    f0 = f0_series(x, sr)
    f0 = f0[~np.isnan(f0)]
    frame_rate = sr / HOP
    if len(f0) < 20:
        return np.nan, np.nan
    rel = (f0 - np.median(f0)) / (np.median(f0) + EPS)
    rel = rel - rel.mean()
    mod = np.abs(np.fft.rfft(rel))
    fmod = np.arange(len(mod)) * (frame_rate / max(len(rel), 2))
    band = np.where((fmod >= VIB_BAND[0]) & (fmod <= VIB_BAND[1]))[0]
    if len(band) == 0:
        return np.nan, np.nan
    rate = float(fmod[band][int(np.argmax(mod[band]))])
    extent = float(np.max(rel) - np.min(rel))
    return rate, extent

def feature_vector(x, sr):
    rms = np.sqrt(np.mean(x * x))
    s_mean = np.mean(spectra(x, sr), axis=0) + EPS
    f = freq_bins(sr)
    e_low = band_energy(x, sr, 0, 2000)
    e_high = band_energy(x, sr, 2000, 4000)
    e_hf = band_energy(x, sr, 4000, sr / 2)
    e_all = band_energy(x, sr, 0, sr / 2)
    rate, extent = vib_features(x, sr)
    f0 = f0_series(x, sr)
    f0 = f0[~np.isnan(f0)]
    jitter = np.median(np.abs(np.diff(f0)) / (f0[1:] + EPS)) if len(f0) > 2 else np.nan
    xc = x[:-1] * x[1:]
    out = {
        "duration_s": float(len(x) / sr),
        "loudness_db": float(20.0 * np.log10(rms + EPS)),
        "spr_db": spr_db(x, sr)[0],
        "spr_mean_db": spr_db(x, sr)[1],
        "hnr_proxy_db": hnr_db_proxy(x, sr),
        "vib_rate": rate,
        "vib_extent": extent,
        "jitter_local": jitter,
        "band_ratio_spr_d": float(10.0 * np.log10(e_high / e_low)),
        "hf_ratio": float(e_hf / e_all),
        "flatness": float(np.exp(np.mean(np.log(s_mean) - np.log(s_mean.mean()))) if s_mean.mean() > 0 else np.mean(s_mean) / np.exp(np.mean(np.log(s_mean)))),
        "zcr": float(np.mean(xc < 0)),
        "centroid_hz": float(np.sum(f * s_mean) / np.sum(s_mean)),
    }
    out = {k: (0.0 if (isinstance(v, float) and np.isnan(v)) else float(v)) for k, v in out.items()}
    return out

if __name__ == "__main__":
    sr = 16000
    t = np.arange(sr) / sr
    f0 = 200 * (1 + 0.03 * np.sin(2 * np.pi * 6 * t))
    ph = 2 * np.pi * np.cumsum(f0) / sr
    x = np.sin(ph) + 0.3 * np.sin(4 * ph) + 0.15 * np.sin(6.3 * ph)
    x = x * (0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * t))
    fv = feature_vector(x, sr)
    print("self-test:", {k: round(v, 4) for k, v in fv.items()})
    assert abs(fv["vib_rate"] - 6.0) < 2.0, "vib rate self-test failed"
    print("features v0 ready; contract per DATA_MANIFEST.md")