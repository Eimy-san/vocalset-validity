import pandas as pd
import numpy as np
import os

base = "/root/vocalset_pilot/raw/annotated/Annotated VocalSet"
out_dir = "/root/vocalset_pilot"

df = pd.read_csv(f"{base}/extended 1/all files.csv", index_col=False)
df.columns = df.columns.str.strip()

rows = []
for fname in sorted(df["File Name"].unique()):
    sub = df[df["File Name"] == fname]
    first = sub.iloc[0]
    sound = sub[sub["Type"] == "Sound"]
    rows.append({
        "file_name": fname,
        "singer_id": str(first["Singer Name"]),
        "gender": str(first["Gender"]),
        "technique": str(first["Technique"]),
        "music_type": str(first["Music Type"]),
        "vowel": str(first["Vowel"]) if pd.notna(first["Vowel"]) else "",
        "total_duration_s": float(first["Total Duration"]),
        "n_notes": len(sub),
        "n_sound": len(sound),
        "n_transition": len(sub[sub["Type"] == "Transition"]),
        "n_rest": len(sub[sub["Type"] == "Rest"]),
        "f0_mean_hz": float(sound["Average F0"].mean()) if len(sound) > 0 else np.nan,
        "f0_median_hz": float(sound["Median F0"].median()) if len(sound) > 0 else np.nan,
        "f0_std_mean": float(sound["Standard deviation F0"].mean()) if len(sound) > 0 else np.nan,
        "raw_csv": f"raw 1/csv/{first['Technique']}/{fname}.csv",
    })

manifest = pd.DataFrame(rows)
manifest.to_csv(f"{out_dir}/data_manifest.csv", index=False)
print(f"Manifest: {len(manifest)} files, {len(manifest.columns)} cols")
print(f"Total duration: {manifest['total_duration_s'].sum()/3600:.2f}h")
print(f"Techniques: {manifest['technique'].nunique()}, Singers: {manifest['singer_id'].nunique()}")
print("Saved to data_manifest.csv")
