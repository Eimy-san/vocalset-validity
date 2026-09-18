import os, sys, json, subprocess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import soundfile as snd

SEEDS = [20250911, 1, 2]
DEVICE = os.environ.get("CNN_DEVICE", "cuda")
OUT_JSON = os.environ.get("CNN_OUT", "/root/vocalset_pilot/cnn_e2e_results.json")
NPROC = os.environ.get("CNN_SEED_ONLY", "")
AUDIO_BASE = "/root/vocalset_pilot/raw/vocalset_audio"
MANIFEST_PATH = "/root/vocalset_pilot/data_manifest.csv"
N_FFT = 2048

torch.set_num_threads(8)

np.random.seed(SEEDS[0])
torch.manual_seed(SEEDS[0])
if DEVICE == "cuda":
    torch.cuda.manual_seed_all(SEEDS[0])

find_out = subprocess.run(["find", AUDIO_BASE, "-name", "*.wav", "-type", "f"],
                          capture_output=True, text=True)
wav_lookup = {}
for line in find_out.stdout.strip().split("\n"):
    fname = os.path.basename(line).replace(".wav", "")
    wav_lookup[fname] = line

def melbank(sr, n_mels=128, fmin=50, fmax=8000):
    def hzm(f): return 2595 * np.log10(1 + f / 700)
    m_pts = np.linspace(hzm(fmin), hzm(fmax), n_mels + 2)
    f_pts = 700 * (10 ** (np.array(m_pts) / 2595)) - 700
    bins = np.floor((N_FFT + 1) * f_pts / sr).astype(int)
    bins = np.clip(bins, 0, N_FFT // 2)
    bank = np.zeros((n_mels, N_FFT // 2 + 1))
    for i in range(n_mels):
        l, c, r = bins[i], bins[i+1], bins[i+2]
        if r <= l:
            continue
        for j in range(l, r):
            if j <= c:
                bank[i, j] = (j - l) / max(c - l, 1)
            else:
                bank[i, j] = (r - j) / max(r - c, 1)
        bank[i, c] = 1.0
    return bank

MELBANK_16K = melbank(16000)
_HANN_2048 = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)

def to_melspec(audio_np, sr=16000):
    if sr != 16000:
        k = int(round(len(audio_np) * 16000 / sr))
        audio_np = np.interp(np.linspace(0, len(audio_np) - 1, k),
                             np.arange(len(audio_np)), audio_np)
    audio_np = audio_np.astype(np.float64)
    n_frames = 1 + max(len(audio_np) - N_FFT, 0) // 64
    idx = np.arange(N_FFT)[None, :] + 64 * np.arange(n_frames)[:, None]
    frames = audio_np[idx] * _HANN_2048[None, :]
    stft_mag = np.abs(np.fft.rfft(frames, n=N_FFT, axis=-1))
    spec = MELBANK_16K @ stft_mag.T
    spec_db = 10 * np.log10(spec + 1e-10)
    spec_db = spec_db - np.max(spec_db)
    return spec_db

MANIFEST = pd.read_csv(MANIFEST_PATH, index_col=False)
tasks = []
label_set = sorted(set(row["technique"] for _, row in MANIFEST.iterrows()
                      if isinstance(row["technique"], str)))
label_map = {t: i for i, t in enumerate(label_set)}
for idx in range(len(MANIFEST)):
    row = MANIFEST.iloc[idx]
    fname = row["file_name"]
    tech = row["technique"]
    if not isinstance(tech, str):
        continue
    wav_path = wav_lookup.get(fname) or wav_lookup.get(fname.replace("slow_", "sow_"))
    if wav_path is None:
        continue
    tasks.append((wav_path, label_map[tech], row["singer_id"], fname))
print(f"Mel-spec tasks: {len(tasks)} files, {len(label_set)} classes", flush=True)

from multiprocessing import Pool
def _spec_one(task):
    wav_path, lab, singer, fname = task
    audio, sr = snd.read(wav_path)
    return to_melspec(np.array(audio), sr=sr).astype(np.float32), lab, singer, fname

print("Pool starting...", flush=True)
with Pool(24, maxtasksperchild=200) as pool:
    results = pool.map(_spec_one, tasks, chunksize=16)
spec_list = [r[0] for r in results]
labels = [r[1] for r in results]
singers = [r[2] for r in results]
fnames = [r[3] for r in results]
print(f"Mel-specs built: {len(spec_list)} files", flush=True)

MAX_FRAMES = 400
def norm_spec(s):
    s = s[:, :MAX_FRAMES]
    pad = MAX_FRAMES - s.shape[1]
    if pad > 0:
        s = np.pad(s, ((0, 0), (0, pad)), mode="constant")
    return s

specs_tensor = np.array([norm_spec(s) for s in spec_list])
specs_tensor = np.where(np.isfinite(specs_tensor), specs_tensor, 0.0)
specs_tensor = np.clip(specs_tensor, -120.0, 0.0)
specs_tensor = (specs_tensor + 120.0) / 120.0
specs_tensor = specs_tensor.astype(np.float32)
specs_tensor = specs_tensor.reshape((specs_tensor.shape[0], 1, specs_tensor.shape[1], MAX_FRAMES))

labels_arr = np.array(labels)
singers_arr = np.array(singers)
n_classes = len(label_set)

class SimpleCNN(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2))
        self.head_lin = nn.Linear(256, n_cls)
    def forward(self, x):
        feats = self.net(x)
        return self.head_lin(feats.mean(axis=-1).mean(axis=-1))

def grouped_folds(groups, k=5, seed=20250911):
    rng = np.random.RandomState(seed)
    unique = sorted(set(groups))
    order = rng.permutation(len(unique))
    fold_of = {unique[order[i]]: i % k for i in range(len(unique))}
    return np.array([fold_of[g] for g in groups])

def uar(y_true, y_pred):
    recalls = []
    for c in np.unique(y_true):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        recalls.append((y_pred[mask] == c).mean())
    return float(np.mean(recalls))

def train_one_fold(X_tr, y_tr, X_val, y_val, seed, epochs=50, batch=32, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SimpleCNN(n_classes)
    if DEVICE == "cuda":
        model = model.cuda()
    counts = np.bincount(y_tr, minlength=n_classes)
    weights = np.minimum(counts.sum() / (n_classes * np.maximum(counts, 1)), 3.0)
    w_tensor = torch.from_numpy(weights.astype(np.float32))
    if DEVICE == "cuda":
        w_tensor = w_tensor.cuda()
    loss_fn = nn.CrossEntropyLoss(weight=w_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr.astype(np.int64))
    X_val_t = torch.from_numpy(X_val)
    y_val_np = y_val
    for ep in range(epochs):
        perm = np.random.permutation(len(X_tr_t))
        model.train()
        for b_start in range(0, len(X_tr_t), batch):
            b_idx = perm[b_start:min(b_start + batch, len(X_tr_t))]
            xb = X_tr_t[b_idx]
            yb = y_tr_t[b_idx]
            if DEVICE == "cuda":
                xb = xb.cuda(); yb = yb.cuda()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        if (ep + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                xa = X_tr_t[:1000]
                if DEVICE == "cuda":
                    xa = xa.cuda()
                tr_acc = (model(xa).cpu().numpy().argmax(axis=-1) == y_tr_t[:1000].numpy()).mean()
            print(f"    ep{ep+1} train-acc(first1000)={tr_acc:.3f}", flush=True)
    model.eval()
    with torch.no_grad():
        xv = X_val_t
        if DEVICE == "cuda":
            xv = xv.cuda()
        yp = model(xv).cpu().numpy().argmax(axis=-1)
    return uar(y_val_np, yp), yp

fold = grouped_folds(singers_arr, k=5, seed=SEEDS[0])
seed_filter = None
if NPROC:
    seed_filter = int(NPROC)
all_results = {}
for seed in SEEDS:
    if seed_filter is not None and seed != seed_filter:
        continue
    fold_uars = []
    fold_preds = {}
    for f in range(5):
        tr = np.where(fold != f)[0]
        te = np.where(fold == f)[0]
        u, yp = train_one_fold(specs_tensor[tr], labels_arr[tr], specs_tensor[te],
                               labels_arr[te], seed)
        fold_uars.append(u)
        for i, j in enumerate(te):
            fold_preds[fnames[j]] = int(yp[i])
        print(f"seed {seed} fold {f+1}: UAR={u:.3f}", flush=True)
    mean_u = float(np.mean(fold_uars))
    std_u = float(np.std(fold_uars))
    print(f"seed {seed}: mean UAR={mean_u:.4f} +/- {std_u:.4f}", flush=True)
    all_results[f"seed_{seed}"] = {"fold_uars": fold_uars, "mean": mean_u, "std": std_u,
                                   "fold_predictions": fold_preds}

if not NPROC:
    with open(OUT_JSON, "w") as fo:
        json.dump({"device": DEVICE, "config": {"epochs": 50, "batch": 32, "lr": 1e-3,
                   "weighted_ce_cap3": True, "bn": True, "mel": "128x400"},
                   "results": all_results}, fo, indent=2)
    print("Saved", OUT_JSON, flush=True)
else:
    with open(f"{OUT_JSON}.seed{seed_filter}", "w") as fo:
        json.dump(all_results[f"seed_{seed_filter}"], fo, indent=2)
    print("Saved seed part", flush=True)
