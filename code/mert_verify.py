import glob
import json
import os
import subprocess

import numpy as np
import pandas as pd
import soundfile as snd
import torch
import transformers as hf

BASE = "/root/vocalset_pilot"
TARGET_SR = 24000
report = {}

print("transformers version:", hf.__version__, flush=True)
report["transformers_version"] = hf.__version__
report["torch_version"] = torch.__version__

for rev_key, MODEL_NAME in [
    ("mert_v1_95m", "m-a-p/MERT-v1-95M"),
    ("mert_v1_330m", "m-a-p/MERT-v1-330M"),
]:
    print(f"=== {MODEL_NAME} ===", flush=True)
    model, info = hf.Wav2Vec2Model.from_pretrained(MODEL_NAME, output_loading_info=True)
    report[rev_key] = {
        "loading_info": {
            k: (list(v)[:40] if k == "missing_keys" else v) for k, v in info.items()
        },
        "n_missing": len(info.get("missing_keys", [])),
        "n_unexpected": len(info.get("unexpected_keys", [])),
        "n_mismatched": len(info.get("mismatched_keys", [])),
    }
    # cache revision
    snaps = sorted(
        glob.glob(
            os.path.expanduser(
                f"~/.cache/huggingface/hub/models--{MODEL_NAME.replace('/', '--')}/snapshots/*"
            )
        )
    )
    report[rev_key]["snapshot_dirs"] = snaps
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

print("=== official implementation comparison (95M) ===", flush=True)
MODEL_NAME = "m-a-p/MERT-v1-95M"
m_w2v2 = hf.Wav2Vec2Model.from_pretrained(MODEL_NAME).eval()
try:
    m_official = hf.AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True).eval()
    report["official_class"] = type(m_official).__name__
except Exception as e:
    report["official_class"] = f"LOAD FAILED: {e}"
    m_official = None

proc = hf.Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)

wav_lookup = {}
result = subprocess.run(
    ["find", f"{BASE}/raw/vocalset_audio", "-name", "*.wav", "-type", "f"],
    capture_output=True,
    text=True,
)
for line in result.stdout.strip().split("\n"):
    if line:
        wav_lookup[os.path.basename(line).replace(".wav", "")] = line

test_files = [
    "f1_scales_f_slow_forte_a",
    "m8_scales_f_slow_piano_e",
    "f2_arpeggios_vibrato_c_a",
]
cache = pd.read_csv(f"{BASE}/mert_stats_features.csv").set_index("file_name")


def prep(fn):
    p = wav_lookup.get(fn) or wav_lookup.get(fn.replace("slow_", "sow_"))
    audio, sr = snd.read(p)
    a = np.array(audio).astype(float)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != TARGET_SR:
        k = int(round(len(a) * TARGET_SR / sr))
        a = np.interp(np.linspace(0, len(a) - 1, k), np.arange(len(a)), a)
    if len(a) < 320:
        a = np.pad(a, (0, 320 - len(a)))
    return proc(a, sampling_rate=TARGET_SR, return_tensors="pt")


comp = {}
for fn in test_files:
    if fn not in cache.index:
        print("skip (not in cache):", fn, flush=True)
        continue
    x = prep(fn)
    with torch.no_grad():
        h1 = m_w2v2(input_values=x.input_values).last_hidden_state
        entry = {"w2v2_shape": list(h1.shape)}
        if m_official is not None:
            try:
                o = m_official(input_values=x.input_values, output_hidden_states=False)
                h2 = getattr(o, "last_hidden_state", None)
                if h2 is None:
                    h2 = o.hidden_states[-1] if hasattr(o, "hidden_states") else None
                if h2 is not None:
                    entry["official_shape"] = list(h2.shape)
                    entry["max_absdiff_hidden"] = float((h1 - h2).abs().max())
            except Exception as e:
                entry["official_error"] = str(e)[:300]
        p1 = (
            torch.cat([h1.mean(-2), h1.std(-2), h1.max(-2).values], dim=-1)
            .cpu()
            .numpy()
            .flatten()
        )
        cached = cache.loc[
            fn, [c for c in cache.columns if c.startswith("stat_")]
        ].values.astype(float)
        entry["pooled_vs_cached_maxabsdiff"] = float(np.abs(p1 - cached).max())
        entry["pooled_vs_cached_cosine"] = float(
            np.dot(p1, cached) / (np.linalg.norm(p1) * np.linalg.norm(cached))
        )
    comp[fn] = entry
    print(fn, json.dumps(entry), flush=True)

report["comparison"] = comp

# config architecture check
cfg = hf.Wav2Vec2Config.from_pretrained(MODEL_NAME)
report["config_architectures"] = getattr(cfg, "architectures", None)

with open(f"{BASE}/mert_verify_report.json", "w") as f:
    json.dump(report, f, indent=1, default=str)
print("Saved mert_verify_report.json", flush=True)
