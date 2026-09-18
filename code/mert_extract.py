import transformers as hf, torch, pandas as pd, numpy as np, os, soundfile as snd, subprocess

MODEL_NAME = "m-a-p/MERT-v1-95M"
OUT_PATH = "/root/vocalset_pilot/mert_stats_features.csv"
AUDIO_BASE = "/root/vocalset_pilot/raw/vocalset_audio"
MANIFEST_PATH = "/root/vocalset_pilot/data_manifest.csv"
TARGET_SR = 24000

print("Loading MERT-v1-95M via Wav2Vec2Model (turbo must be active)...", flush=True)
model = hf.Wav2Vec2Model.from_pretrained(MODEL_NAME)
processor = hf.Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
print("Loaded.", flush=True)

model = model.cuda()
model.eval()

find_out = subprocess.run(["find", AUDIO_BASE, "-name", "*.wav", "-type", "f"],
                          capture_output=True, text=True)
wav_lookup = {}
for line in find_out.stdout.strip().split("\n"):
    fname = os.path.basename(line).replace(".wav", "")
    wav_lookup[fname] = line
print(f"WAV lookup: {len(wav_lookup)} files", flush=True)

MANIFEST = pd.read_csv(MANIFEST_PATH, index_col=False)
print(f"Loaded manifest: {len(MANIFEST)} files", flush=True)

done_names = set()
if os.path.exists(OUT_PATH):
    prev = pd.read_csv(OUT_PATH)
    done_names = set(prev["file_name"].tolist())
    print(f"Resuming: {len(done_names)} already done", flush=True)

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
    if fname in done_names:
        continue
    wav_path = wav_lookup.get(fname)
    if wav_path is None:
        wav_path = wav_lookup.get(fname.replace("slow_", "sow_"))
    if wav_path is None:
        continue
    audio, sr = snd.read(wav_path)
    audio_np = np.array(audio).astype(float)
    if sr != TARGET_SR:
        k = int(round(len(audio_np) * TARGET_SR / sr))
        audio_np = np.interp(np.linspace(0, len(audio_np) - 1, k),
                             np.arange(len(audio_np)), audio_np)
    if len(audio_np) < 320:
        audio_np = np.pad(audio_np, (0, 320 - len(audio_np)), mode="constant")
    x = processor(audio_np, sampling_rate=TARGET_SR, return_tensors="pt")
    with torch.no_grad():
        out = model(input_values=x.input_values.cuda())
        hidden = out.last_hidden_state
        if EMB_DIM is None:
            EMB_DIM = hidden.shape[-1]
            print(f"MERT hidden dim={EMB_DIM}", flush=True)
        m = hidden.mean(axis=-2).cpu().numpy().flatten()
        s = hidden.std(axis=-2).cpu().numpy().flatten()
        mx = hidden.max(axis=-2).values.cpu().numpy().flatten()
        pooled = np.concatenate([m, s, mx]).tolist()
    entry = {"file_name": fname, "technique": tech, "singer_id": singer}
    for i, v in enumerate(pooled):
        entry[f"stat_{i:04d}"] = v
    OUT_ROWS.append(entry)
    PROCESSED += 1
    if PROCESSED % 250 == 0:
        all_rows = OUT_ROWS
        pd.DataFrame(all_rows).to_csv(OUT_PATH)
        print(f"[{PROCESSED}] checkpoint saved", flush=True)

if os.path.exists(OUT_PATH) and done_names:
    prev = pd.read_csv(OUT_PATH)
    df_out = pd.concat([prev, pd.DataFrame(OUT_ROWS)], ignore_index=True)
else:
    df_out = pd.DataFrame(OUT_ROWS)
df_out.to_csv(OUT_PATH)
print(f"MERT stats features saved: {len(df_out)} files x {EMB_DIM * 3} dims -> {OUT_PATH}", flush=True)
