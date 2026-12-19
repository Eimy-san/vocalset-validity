import transformers as hf, torch, pandas as pd, numpy as np, os, sys, json, soundfile as snd, subprocess, time

# Multi-checkpoint frozen SSL extraction on VocalSet (statistics pooling, same
# method as ssl_stats_extract.py / mert_extract.py). Resume-safe per checkpoint.

AUDIO_BASE = "/root/vocalset_pilot/raw/vocalset_audio"
MANIFEST_PATH = "/root/vocalset_pilot/data_manifest.csv"
OUT_DIR = "/root/vocalset_pilot/ssl_multi"
os.makedirs(OUT_DIR, exist_ok=True)

# kind: model class; sr: native input rate of the checkpoint
# Batch 2: completed batch-1 checkpoints are skipped via the row-count check.
CHECKPOINTS = [
    ("facebook/wav2vec2-large-xlsr-53", "w2v2-large-xlsr53", 16000, "w2v2"),
    ("facebook/data2vec-audio-base", "data2vec-base", 16000, "w2v2"),
    ("microsoft/wavlm-large", "wavlm-large", 16000, "wavlm"),
    ("m-a-p/music2vec-v1", "music2vec-v1", 24000, "w2v2"),
]

find_out = subprocess.run(
    ["find", AUDIO_BASE, "-name", "*.wav", "-type", "f"], capture_output=True, text=True
)
wav_lookup = {}
for line in find_out.stdout.strip().split("\n"):
    fname = os.path.basename(line).replace(".wav", "")
    wav_lookup[fname] = line
print(f"WAV lookup: {len(wav_lookup)} files", flush=True)

MANIFEST = pd.read_csv(MANIFEST_PATH, index_col=False)
print(f"Manifest: {len(MANIFEST)} rows", flush=True)


def load_model(hf_id, kind):
    if kind == "w2v2":
        model = hf.Wav2Vec2Model.from_pretrained(hf_id)
        processor = hf.Wav2Vec2FeatureExtractor.from_pretrained(hf_id)
    elif kind == "hubert":
        model = hf.HubertModel.from_pretrained(hf_id)
        processor = hf.Wav2Vec2FeatureExtractor.from_pretrained(hf_id)
    elif kind == "wavlm":
        model = hf.WavLMModel.from_pretrained(hf_id)
        processor = hf.Wav2Vec2FeatureExtractor.from_pretrained(hf_id)
    model = model.cuda().eval()
    return model, processor


for hf_id, short, target_sr, kind in CHECKPOINTS:
    out_path = os.path.join(OUT_DIR, f"{short}_stats_features.csv")
    done_names = set()
    prev_df = None
    if os.path.exists(out_path):
        prev_df = pd.read_csv(out_path)
        done_names = set(prev_df["file_name"].tolist())
    if len(done_names) >= 2687:
        print(
            f"[{short}] already complete ({len(done_names)} rows), skipping", flush=True
        )
        continue
    print(f"=== {short} ({hf_id}) sr={target_sr} ===", flush=True)
    t0 = time.time()
    try:
        model, processor = load_model(hf_id, kind)
    except Exception as e:
        print(f"[{short}] LOAD FAILED: {e}", flush=True)
        continue
    emb_dim = None
    rows = []
    processed = 0
    failed = 0
    for idx in range(len(MANIFEST)):
        row = MANIFEST.iloc[idx]
        fname = row["file_name"]
        tech = row["technique"]
        singer = row["singer_id"]
        if not isinstance(tech, str):
            continue
        if fname in done_names:
            continue
        wav_path = wav_lookup.get(fname)
        if wav_path is None:
            wav_path = wav_lookup.get(fname.replace("slow_", "sow_"))
        if wav_path is None:
            failed += 1
            continue
        try:
            audio, sr = snd.read(wav_path)
            audio_np = np.array(audio).astype(float)
            if sr != target_sr:
                k = int(round(len(audio_np) * target_sr / sr))
                audio_np = np.interp(
                    np.linspace(0, len(audio_np) - 1, k),
                    np.arange(len(audio_np)),
                    audio_np,
                )
            if len(audio_np) < 320:
                audio_np = np.pad(audio_np, (0, 320 - len(audio_np)), mode="constant")
            x = processor(audio_np, sampling_rate=target_sr, return_tensors="pt")
            with torch.no_grad():
                out = model(input_values=x.input_values.cuda())
                hidden = out.last_hidden_state
                if emb_dim is None:
                    emb_dim = hidden.shape[-1] * 3
                    print(
                        f"[{short}] hidden={hidden.shape[-1]} stats_dim={emb_dim}",
                        flush=True,
                    )
                pooled = (
                    np.concatenate(
                        [
                            hidden.mean(axis=-2).cpu().numpy(),
                            hidden.std(axis=-2).cpu().numpy(),
                            hidden.max(axis=-2).values.cpu().numpy(),
                        ]
                    )
                    .flatten()
                    .tolist()
                )
        except Exception as e:
            print(f"[{short}] FAIL {fname}: {str(e)[:100]}", flush=True)
            failed += 1
            continue
        entry = {"file_name": fname, "technique": tech, "singer_id": singer}
        for i, v in enumerate(pooled):
            entry[f"stat_{i:04d}"] = v
        rows.append(entry)
        processed += 1
        if processed % 250 == 0:
            pd.DataFrame(rows).to_csv(out_path, index=False)
            el = time.time() - t0
            print(f"[{short}] {processed} done, {el:.0f}s elapsed", flush=True)
    if prev_df is not None and len(prev_df) > 0 and len(rows) > 0:
        df_out = pd.concat([prev_df, pd.DataFrame(rows)], ignore_index=True)
    elif len(rows) > 0:
        df_out = pd.DataFrame(rows)
    else:
        df_out = prev_df
    if df_out is not None:
        df_out.to_csv(out_path, index=False)
    print(
        f"[{short}] DONE: {len(df_out) if df_out is not None else 0} rows, "
        f"failed={failed}, {time.time() - t0:.0f}s total",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()

print("ALL CHECKPOINTS COMPLETE", flush=True)
