import pandas as pd

base = "/root/vocalset_pilot/raw/annotated/Annotated VocalSet"
for i in [1,2,3,4]:
    df = pd.read_csv(f"{base}/extended {i}/all files.csv", index_col=False)
    df.columns = df.columns.str.strip()
    nfiles = df["File Name"].nunique()
    types = sorted(df["Type"].dropna().astype(str).unique())
    print(f"extended {i}: rows={len(df)} cols={len(df.columns)} files={nfiles} types={types}")
    if i > 1:
        print(f"  cols: {list(df.columns)[:10]}")
