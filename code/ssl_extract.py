import transformers as hf, torch, pandas as pd, numpy as np, os, soundfile as snd

MODEL_NAME = "facebook/wav2vec2-base"
OUT_PATH = "/root/vocalset_pilot/ssl_wav2vec2_features.csv"
AUDIO_BASE = "/root/vocalset_pilot/raw/vocalset_audio"
MANIFEST_PATH = "/root/vocalset_pilot/data_manifest.csv"

print("Loading wav2vec2-base...", flush=True)
processor = hf.Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
model = hf.Wav2Vec2Model.from_pretrained(MODEL_NAME)
print("Model loaded.", flush=True)

MANIFEST = pd.read_csv(MANIFEST_PATH, index_col=False)
print(f"Loaded manifest: {len(MANIFEST)} files", flush=True)

DEVICE = torch.cuda.cuda()
print(f"Device: {DEVICE}", flush=True)

OUT_ROWS = []
for idx in range(len(MANIFEST)):
    row = MANIFEST.iloc[idx]
    fname = row["File Name"]
    tech = row["Technique"]
    singer = row["Singer Name"]
    wav_path = f"{AUDIO_BASE}/{fname}.wav"
    audio, sr = snd.read(wav_path)
    audio_np = np.array(audio)
    if len(audio_np) < 320:
        pad_len = 320 - len(audio_np)
        audio_np = np.pad(audio_np, (0, pad_len), mode="constant")
    inputs = processor(audio_np.astype(float), sampling_rate=sr, return_tensors=True)
    inputs_gpu = {k: v.to(DEVICE) for k, v in inputs.items()}
    model.set_eval()
    with torch.no_grad():
        outputs = model(*inputs_gpu.values())
        last_hidden = outputs.last_hidden_states
        pooled_vals = last_hidden.mean(axis=-1).detach().numpy().flatten().tolist()
        pooled_dim = len(pooled_vals)
    OUT_ROWS.append({
        "File Name": fname, "Technique": tech, "Singer": singer,
        "ssl_dim": pooled_dim,
        **{f"ssl_{i:03d}": v for i, v in enumerate(pooled_vals)}
    })
    print(f"[{idx+1}/{len(MANIFEST)}] {fname}: dim={pooled_dim}", flush=True)

df_ssl = pd.DataFrame(OUT_ROWS)
df_ssl.to_csv(OUT_PATH)
print(f"SSL features saved: {len(df_ssl)} files x {pooled_dim} dims", flush=True)
