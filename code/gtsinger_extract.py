import transformers as hf, torch, pandas as pd, numpy as np, os, sys, soundfile as snd, time

# Frozen multi-checkpoint SSL feature extraction on the GTSinger subset
# (Breathy + Vibrato song folders, EN/IT/JA/KO). Same statistics pooling as
# the VocalSet pipeline (mean/std/max over hidden states).

AUDIO_BASE = "/root/autodl-tmp/gtsinger"
LABELS = f"{AUDIO_BASE}/gtsinger_labels.csv"
OUT_DIR = f"{AUDIO_BASE}/features"
os.makedirs(OUT_DIR, exist_ok=True)

CHECKPOINTS = [
    ("facebook/wav2vec2-base", "w2v2-base", 16000, "w2v2"),
    ("facebook/wav2vec2-large-xlsr-53", "w2v2-large-xlsr53", 16000, "w2v2"),
    ("facebook/hubert-base-ls960", "hubert-base", 16000, "hubert"),
    ("facebook/hubert-large-ll60k", "hubert-large", 16000, "hubert"),
    ("microsoft/wavlm-base", "wavlm-base", 16000, "wavlm"),
    ("microsoft/wavlm-base-plus", "wavlm-base-plus", 16000, "wavlm"),
    ("microsoft/wavlm-large", "wavlm-large", 16000, "wavlm"),
    ("m-a-p/MERT-v1-95M", "mert-v1-95m", 24000, "w2v2"),
    ("m-a-p/MERT-v1-330M", "mert-v1-330m", 24000, "w2v2"),
]

df = pd.read_csv(LABELS)
print(f"utterances: {len(df)}", flush=True)


_SONG_DIRS = {}


def _build_song_index():
    for lang in os.listdir(AUDIO_BASE):
        lp = os.path.join(AUDIO_BASE, lang)
        if not os.path.isdir(lp):
            continue
        for singer in os.listdir(lp):
            sp = os.path.join(lp, singer)
            if not os.path.isdir(sp):
                continue
            for tech in os.listdir(sp):
                tp = os.path.join(sp, tech)
                if not os.path.isdir(tp):
                    continue
                for song in os.listdir(tp):
                    sop = os.path.join(tp, song)
                    if os.path.isdir(sop):
                        _SONG_DIRS[(lang, singer, tech, song.lower())] = sop


def resolve_path(item_name):
    language, singer, tech, song, group, idx = item_name.split("#")
    base = _SONG_DIRS.get((language, singer, tech, song.lower()))
    if base is None:
        return None
    for cand in [
        f"{base}/{group}/{idx}.wav",
        f"{base}/{group}/{idx}.WAV",
    ]:
        if os.path.exists(cand):
            return cand
    return None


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
    return model.cuda().eval(), processor


# verify path resolution first
_build_song_index()
missing = sum(1 for it in df["item_name"] if resolve_path(it) is None)
print(f"path resolution check: {len(df) - missing}/{len(df)} found", flush=True)
if missing > len(df) * 0.02:
    sys.exit("too many unresolved paths - aborting")

for hf_id, short, target_sr, kind in CHECKPOINTS:
    out_path = os.path.join(OUT_DIR, f"gts_{short}_stats.csv")
    done = set()
    prev = None
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        done = set(prev["item_name"].tolist())
    if len(done) >= len(df):
        print(f"[{short}] complete ({len(done)}), skipping", flush=True)
        continue
    print(f"=== {short} ({hf_id}) sr={target_sr} ===", flush=True)
    t0 = time.time()
    model, processor = load_model(hf_id, kind)
    rows = []
    processed = 0
    failed = 0
    emb_dim = None
    for _, r in df.iterrows():
        item = r["item_name"]
        if item in done:
            continue
        wav = resolve_path(item)
        if wav is None:
            failed += 1
            continue
        try:
            audio, sr = snd.read(wav)
            audio_np = np.array(audio).astype(float)
            if audio_np.ndim > 1:
                audio_np = audio_np.mean(axis=1)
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
            print(f"[{short}] FAIL {item}: {str(e)[:100]}", flush=True)
            failed += 1
            continue
        entry = {
            "item_name": item,
            "language": r["language"],
            "singer_id": r["singer_id"],
            "technique_song": r["technique_song"],
            "group": r["group"],
        }
        for i, v in enumerate(pooled):
            entry[f"stat_{i:04d}"] = v
        rows.append(entry)
        processed += 1
        if processed % 500 == 0:
            pd.DataFrame(rows).to_csv(out_path, index=False)
            print(f"[{short}] {processed} done, {time.time() - t0:.0f}s", flush=True)
    if prev is not None and len(prev) and rows:
        df_out = pd.concat([prev, pd.DataFrame(rows)], ignore_index=True)
    elif rows:
        df_out = pd.DataFrame(rows)
    else:
        df_out = prev
    if df_out is not None:
        df_out.to_csv(out_path, index=False)
    print(
        f"[{short}] DONE: {len(df_out) if df_out is not None else 0} rows, failed={failed}, {time.time() - t0:.0f}s",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()

print("GTSINGER EXTRACTION COMPLETE", flush=True)
