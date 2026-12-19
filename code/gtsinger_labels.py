import json, os
import pandas as pd

# Build utterance-level label table for GTSinger subset (EN/IT/JA/KO,
# Breathy + Vibrato song folders). Group-level task: {Tech}_Group vs
# Control_Group of the same songs (controlled same-song comparison).

META = "/root/autodl-tmp/gtsinger/All_metadata.json"
OUT = "/root/autodl-tmp/gtsinger"

LANGS = {"English": "EN", "Italian": "IT", "Japanese": "JA", "Korean": "KO"}
TARGET_TECHS = ["Breathy", "Vibrato"]
UNVOICED = {"<AP>", "<SP>", "<UNK>"}

meta = json.load(open(META))
rows = []
for r in meta:
    item = r["item_name"]
    parts = item.split("#")
    if len(parts) != 6:
        print("unexpected item_name:", item)
        continue
    language, singer, tech_song, song, group, idx = parts
    if language not in LANGS or tech_song not in TARGET_TECHS:
        continue
    ph = r["ph"]
    ph_durs = r["ph_durs"]
    voiced_idx = [i for i, p in enumerate(ph) if p not in UNVOICED]
    n_breathy = sum(1 for i in voiced_idx if r["breathy_tech"][i] == 1)
    n_vibrato = sum(1 for i in voiced_idx if r["vibrato_tech"][i] == 1)
    n_falsetto = sum(1 for i in voiced_idx if r["falsetto_tech"][i] == 1)
    n_pharyngeal = sum(1 for i in voiced_idx if r["pharyngeal_tech"][i] == 1)
    rows.append(
        {
            "item_name": item,
            "language": LANGS[language],
            "language_full": language,
            "singer_id": singer,
            "technique_song": tech_song,
            "song": song,
            "group": group,
            "seg_idx": idx,
            "n_phonemes": len(ph),
            "n_voiced": len(voiced_idx),
            "n_breathy": n_breathy,
            "n_vibrato": n_vibrato,
            "n_falsetto": n_falsetto,
            "n_pharyngeal": n_pharyngeal,
            "density_breathy": n_breathy / max(len(voiced_idx), 1),
            "density_vibrato": n_vibrato / max(len(voiced_idx), 1),
            "duration_s": float(sum(ph_durs)),
        }
    )

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/gtsinger_labels.csv", index=False)
print(f"saved {len(df)} utterances")
print(df.groupby(["language_full", "technique_song", "group"]).size().to_string())
print("\nsingers:", sorted(df["singer_id"].unique()))
print("songs:", df["song"].nunique())
summary = df.groupby(["language_full", "technique_song", "group"]).size().to_dict()
json.dump(
    {str(k): int(v) for k, v in summary.items()},
    open(f"{OUT}/gtsinger_label_summary.json", "w"),
    indent=2,
    default=str,
)
