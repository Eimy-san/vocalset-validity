import re, shutil, subprocess, zipfile
from pathlib import Path

ROOT = Path("/Users/jingzeli/Documents/ScienceGuru/Music-DL/paper/hssc")
FIGS = Path("/Users/jingzeli/Documents/ScienceGuru/Music-DL/paper/figures")
OUT = ROOT / "submission"
TMP = ROOT / "_zipbuild"

MAP = {
    "figures/Figure1.png": "Figure1.png",
    "figures/fig4_info.pdf": "Figure2.pdf",
    "figures/fig3_perclass.pdf": "Figure3.pdf",
    "figures/fig2_protocol.pdf": "Figure4.pdf",
    "figures/fig5_checkpoints.pdf": "Figure5.pdf",
}

shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir()
tex = (ROOT / "hssc_main.tex").read_text()
for old, new in MAP.items():
    assert tex.count(old) == 1, f"missing includegraphics {old}"
    tex = tex.replace(old, new)
assert "figures/" not in tex, "leftover figures/ path"
(TMP / "manuscript.tex").write_text(tex)
for old, new in MAP.items():
    shutil.copy2(FIGS / Path(old).name, TMP / new)

for _ in range(2):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "manuscript.tex"],
                       cwd=TMP, capture_output=True, text=True)
    assert r.returncode == 0, "compile failed"
log = (TMP / "manuscript.log").read_text()
assert log.count("Overfull") == 0 and "undefined" not in log, "zip build not clean"
pdf_pages = re.search(r"Output written on manuscript.pdf \((\d+) pages", log).group(1)

zpath = OUT / "hssc-manuscript.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(TMP / "manuscript.tex", "manuscript.tex")
    for new in MAP.values():
        z.write(TMP / new, new)
names = zipfile.ZipFile(zpath).namelist()
assert len(names) == 6 and all("/" not in n and "_" not in n for n in names), names
print("zip files:", names)
print("zipbuild pages:", pdf_pages)
