import transformers as hf, torch, pandas as pd, numpy as np, os, soundfile as snd, subprocess

MODEL_NAME = "facebook/wav2vec2-base"
OUT_PATH = "/root/vocalset_pilot/ssl_stats_features.csv"
AUDIO_BASE = "/root/vocalset_pilot/raw/vocalset_audio"
MANIFEST_PATH = "/root/vocalset_pilot/data_manifest.csv"

print("Loading wav2vec2-base (turbo same-shell; re-HEADs hub)...", flush=True)
model = hf.Wav2Vec2Model.from_pretrained(MODEL_NAME)
processor = hf.Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
print("Loaded.", flush=True)

model = model.cuda()
try:
    model.set_eval()
except Exception as e:
    print(f"eval-mode skip: {str(e)[:80]}", flush=True)

find_out = subprocess.run(
    ["find", AUDIO_BASE, "-name", "*.wav", "-type", "f"],
    capture_output=True, text=True
)
wav_lookup = {}
for line in find_out.stdout.strip().split("\n"):
    fname = os.path.basename(line).replace(".wav", "")
    wav_lookup[fname] = line
print(f"WAV lookup: {len(wav_lookup)} files", flush=True)

MANIFEST = pd.read_csv(MANIFEST_PATH, index_col=False)
print(f"Loaded manifest: {len(MANIFEST)} files", flush=True)

EMB_DIM = None
OUT_ROWS = []
PROCESSED = 0
for idx in range(len(MANIFEST)):
    row = MANIFEST.iloc[idx]
    fname = row["file_name"]
    tech = row["technique"]
    singer = row["singer_id"]
    if not isinstance(tech, str):
        continue
    wav_path = wav_lookup.get(fname)
    if wav_path is None:
        continue
    audio, sr = snd.read(wav_path)
    audio_np = np.array(audio).astype(float)
    if sr != 16000:
        k = int(round(len(audio_np) * 16000 / sr))
        audio_np = np.interp(np.linspace(0, len(audio_np) - 1, k),
                             np.arange(len(audio_np)), audio_np)
    if len(audio_np) < 320:
        audio_np = np.pad(audio_np, (0, 320 - len(audio_np)), mode="constant")
    x = processor(audio_np, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        out = model(input_values=x.input_values.cuda())
        hidden = out.last_hidden_state
        if EMB_DIM is None:
            EMB_DIM = hidden.shape[-1] * 3
            print(f"SSL stats dim={EMB_DIM} (mean+std+max x {hidden.shape[-1]})", flush=True)
        mh = hidden.mean(axis=-2).cpu().numpy()
        sh = hidden.std(axis=-2).cpu().numpy()
        xh = hidden.max(axis=-2).values.cpu().numpy()
        pooled = np.concatenate([mh, sh, xh]).flatten().tolist()
    entry = {"file_name": fname, "technique": tech, "singer_id": singer}
    for i, v in enumerate(pooled):
        entry[f"stat_{i:04d}"] = v
    OUT_ROWS.append(entry)
    PROCESSED += 1
    if PROCESSED % 250 == 0:
        pd.DataFrame(OUT_ROWS).to_csv(OUT_PATH)
        print(f"[{PROCESSED}] checkpoint saved", flush=True)

df_ssl = pd.DataFrame(OUT_ROWS)
df_ssl.to_csv(OUT_PATH)
print(f"SSL stats saved: {len(df_ssl)} files x {EMB_DIM} dims -> {OUT_PATH}", flush=True)
