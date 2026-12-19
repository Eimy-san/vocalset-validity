# HSSC Submission Checklist — Measurement validity of automated vocal-technique assessment

Journal: *Humanities and Social Sciences Communications* (HSSC, Palgrave/Springer Nature, ISSN 2662-9992)
Portal: https://submission.springernature.com/new-submission/41599/3
Peer-review option chosen: **single-anonymised** (author info stays in the manuscript)
Article type: **Article** (original research)
Prepared: 2026-12-16 · **Upgraded 2026-12-19: multi-checkpoint grid + GTSinger external validation** · **Revised 2026-12-19 (evening): GPT-review round — within-singer paired-dynamics analysis, cross-corpus re-wording, Figure 1 redrawn, S12–S13 added** · Package: `paper/hssc/submission/`

## First-submission requirements (per journal checklist)

| Requirement | Journal rule | Status | Where |
|---|---|---|---|
| Article file format | doc/docx/TeX (not PDF) | ✅ TeX (standard `article.cls`, default Computer Modern, `graphicx`) | `submission/hssc_main.tex` |
| Single file with all parts | abstract, body, methods, references in ONE file | ✅ | `hssc_main.tex` |
| References inline | no BibTeX; paste list into .tex; no `\bibliography`/`\bibliographystyle` | ✅ inline, journal author-year style, alphabetical, 25 entries (added Kane 2013; Yuan et al. 2023 MARBLE, both registry-verified via bib_fetch) | `hssc_main.tex` (References) |
| Abstract ≤ ~300 words, no subheadings/refs, no first person | ✅ 295 words incl. grid + GTSinger + paired-analysis sentences | `hssc_main.tex` |
| Title ≤150 chars, sentence case, no symbols | ✅ 112 chars | `hssc_main.tex` |
| Body ≤ ~8,000 words (excl. abstract/tables/legends/refs) | ✅ 7,150 main-text words (build reports 8,729 incl. abstract/legends/refs) — added §3.4 paired-dynamics analysis | `hssc_main.tex` |
| Key statement: Competing interests | mandatory | ✅ "The authors declare no competing interests." | end matter |
| Key statement: Data availability | mandatory; repository link + citation | ✅ Zenodo DOIs (VocalSet 1442513, Annotated-VocalSet 7061507) + GTSinger (HF, CC BY-NC-SA 4.0) + GitHub repo | end matter |
| Key statement: Ethics declaration | mandatory (null OK) | ✅ secondary analysis, no new human data | end matter |
| Key statement: Author contributions | mandatory; names/initials | ✅ Y.W./C.S./J.Z.L., equal-contribution wording | end matter |
| Research data for review | data available to referees (supplementary file or repository) | ✅ derived tables/results in public repo; corpora public on Zenodo | Data availability stmt |
| Figures as separate files | one file per figure, not embedded; sub-panels combined | ✅ Figure1–5 (Figure1 = AI-redrawn study-design image, 2026-12-19; Figure5 = checkpoint grid + GTSinger, legend/caption-consistent) | `submission/figures/` |
| Figure legends at end of article file | not in figure files | ✅ "Figure legends" section at end | `hssc_main.tex` |
| Tables editable, not images | ≤12 display items total (5 figs + 4 main tables = 9) | ✅ embedded in TeX | `hssc_main.tex` |
| Supplementary Information | single combined file; will be published with the article | ✅ single PDF, now S1–S13 (S12 technique–context support matrix; S13 paired-dynamics details; 11 pages, 0 undef/0 overfull) | `submission/Supplementary_Information.pdf` |
| Cover letter (optional) | recommended here for scope-fit argument | ✅ updated 2026-12-19 | `submission/cover_letter_hssc.pdf` |
| UK English | house style uses -ize (Oxford); US-only spellings avoided | ✅ checked |
| Statistical guidelines | test names, n, alpha, exact p, ± labelled SD | ✅ retained from manuscript |

## ⚠️ Open items before clicking Submit

1. **Figure 1 is an AI-generated infographic** (`Figure1.png`, redrawn via image_generate on 2026-12-19 per user instruction). Springer Nature policy does not permit generative-AI images for publication. User decision 2026-12-16: keep for now, redraw (TikZ/vector) before actual submission. **This still blocks submission until resolved; the 2026-12-19 redraw does not change the policy issue.**
2. **Prior rejection (Behavior Research Methods)**: the two desk-reject criticisms (single corpus; one checkpoint per domain) are now addressed by §3.5 (checkpoint grid) and §3.6 (GTSinger external validation); the prior record may be visible to HSSC editors.
3. **APC**: £1,390 / $1,990 / €1,590 + VAT, payable on acceptance (CC BY or CC BY-NC-ND). No waiver application planned; confirm funding source.
4. **GitHub repo visibility**: cover letter/manuscript cite https://github.com/Eimy-san/vocalset-validity — ensure the repo (or at least README + results) is public or accessible to referees at submission time; README states license "to be chosen by the authors before release".
5. Title/abstract entered in the submission system must be **identical** to the manuscript file.
6. After upload, check PDF built by the system has correct figure numbering (figures are numbered by `\refstepcounter`; order Figure 1 study design → 2 info → 3 per-class → 4 protocol → 5 checkpoints/GTSinger).
7. GitHub repo `Eimy-san/vocalset-validity` is stale relative to the revised manuscript (new results JSON, S12–S13, revised text); sync before submission or state in the data-availability statement which artefacts referees can rely on.

## Source files (for future edits)

- Reframed sections: `paper/hssc/sections/` (abstract/intro/discussion edited for the education/pedagogy framing; method/results unchanged)
- Assembler: `paper/hssc/build_hssc.py` → run `python3 build_hssc.py` after editing sections, then `pdflatex hssc_main.tex` twice (in `paper/hssc/`, figures symlinked from `../figures`)
- Cover letter source: `paper/hssc/cover_letter_hssc.tex`
- Supplement source: `paper/supplement.tex` (S9–S11 added 2026-12-19)
- Upgrade tables generator: `code/make_upgrade_tables.py` (reads `data/results/*.json`)
- Upgrade figure: `code/make_figure_checkpoints.py` → `paper/figures/fig5_checkpoints.pdf`

## 2026-12-19 upgrade summary (BRM desk-reject response)

| BRM criticism | Upgrade | Evidence |
|---|---|---|
| Evidence from a single corpus | External validation on GTSinger (EN/IT/JA/KO, 11 professional singers, 120 songs, 3,254 utterances; breathy 868v868, vibrato 759v759 same-song contrasts) | `gtsinger_results.json`; main §3.6, Table 4, Figure 5b; supplement S10–S11 |
| One checkpoint per pretrained domain | Nine-checkpoint frozen grid (7 speech: w2v2-base, w2v2-large-xlsr53, hubert-base/large, wavlm-base/base+/large; 2 music: MERT-95M/330M) | `multi_checkpoint_results.json`; main §3.5, Table 3, Figure 5a; supplement S9 |
- Journal guidelines: https://www.nature.com/palcomms/author-instructions/submission-instructions · https://www.nature.com/palcomms/author-instructions/checklists

## 2026-12-19 (evening) GPT-review revision summary

External GPT review was obtained and every verifiable claim was re-checked against the codebase before adoption. Confirmed and fixed: peak-normalized loudness mis-description (feature is a within-recording level, not calibrated absolute loudness; method + S8 + §3.3 rewritten, and an absolute-level re-derivation was run instead of deleting the claim); "linear SVM" → RBF-kernel SVC (method/results/S1); S2 columns corrected (LogReg/MLP; no RF run exists); S7 vibrato-extent units Hz; S8 m8 exclusion story corrected (missing technique label in manifest, features were computed; MERT loads via Wav2Vec2Model); page-13 naked data block removed; Figure 5b missing models restored (key-name mismatch) and legend/caption colours corrected; partially crossed design stated with new S12 support matrix (323/340 singer–technique cells; 487/1,360 singer×context×technique; context-only UAR 0.131); GTSinger renamed cross-corpus study (separately fitted classifiers; recording-condition labels; language+song confound noted). New content: §3.4 within-singer paired-dynamics analysis (paired ranking 0.891–0.951; two-way singer-disjoint detection 0.644–0.819; absolute-level variant; post hoc/exploratory framing with per-singer spreads in S13), Kane (2013) validity framing + construct-hierarchy scope note, MARBLE cited to bound contribution. Word budget respected (abstract 295; body 7,150).

## 2026-12-19 (late) GPT round-2 review revision summary

Second external GPT review (HSSC_revision_review.md + HSSC_HC34.zip recheck package) processed item-by-item with local/server verification before adoption; GPT reference numbers used only as cross-checks.

**Verified as correct and fixed:**
- Abstract 312 words -> rewritten to **217 words** with the two teaching judgments opening (within-singer comparison vs. unfamiliar-singer single-take judgment); binary range updated to 0.64–0.83.
- Dynamics re-run on the **full 2,687** recordings: the four missing m8 waveforms were recovered by applying the audit's `sow`/`slow` filename mapping when locating distributed waveforms (one further m8 take has no technique label). 17-class HC34 0.6079 now equals Table 1 exactly; slow legato pairs 101 -> **105**; all S13 tables updated; the old 2,683-vs-2,687 discrepancy note removed.
- **MERT loading verified against official implementations** (replaces the invalid "above-chance proves loading" argument in S8): 0 missing/0 unexpected/0 mismatched keys for 95M and 330M; Wav2Vec2Model forward pass bit-identical to official MERTModel (max absdiff 0.0); cached features reproduce to float32 precision (cosine 0.99999996). `data/results/mert_verify_report.json`.
- HC34-abs -> **HC34-RMS** (waveform RMS in dBFS; gain-dependent, not calibrated sound pressure) across method/results/S13.
- Feature-description honesty in S7/method: spr = band-peak contrast (2–4 kHz vs <2 kHz dB difference, median/mean); F0-domain vib_extent numerically equals f0_range (kept for reproducibility, duplicate-column regularization note added); jitter columns = frame-to-frame relative-change proxies.
- Cross-section conflicts: Table 2 w2v2-base 0.582 -> **0.581** (matches Table 3 58.1%); CNN "collapsed" -> "reached only 0.309, an order of magnitude above chance, fold SD 0.130–0.165"; WavLM Large 0.607 does NOT edge past HC34 0.608 (only XLS-R-53 0.635 does; WavLM family spread 0.516–0.607 = 9.1 points); "per MERT variant" 60-split claim kept — 330M summary verified in `multi_checkpoint_results.json` (+0.096 ± 0.030) and S5 note added; rho = −0.265 labelled as computed on the handcrafted battery, "no clear association was observed"; singer-ID wording fixed to "known singers on held-out songs" (5–17 songs/singer verified in gtsinger_labels.csv); GTSinger phoneme-annotation contradiction removed; "unseen studios"/"four new languages"/"shares no language" deleted; S10 now carries per-model random-utterance columns (0.05–0.09 breathy / 0.03–0.16 vibrato gaps).
- Overclaims removed: "the failure is cross-singer calibration" replaced by the agreed scope text (analyses differ in samples/rules/metrics; motivate testing singer-specific references, do not identify calibration as cause); "feedback ... can be trusted" -> "rests on the strongest evidence base"; §4.5+§4.6 merged with a closing paragraph answering the two teaching questions; "per-singer spreads accompany every number" deleted.
- New **same-fold partner control** (exploratory, descriptive): HC34 self 0.895/0.898 vs other-singer 0.857/0.815; HC34-RMS 0.914/0.949 vs 0.943/0.885 (slow-legato reversed); MERT 0.905/0.901 vs 0.886/0.866 — reported with reuse/octave caveats (S13d + main §3.4).
- Compliance: single corresponding author (Yi Wang); ethics + informed-consent statements rewritten as honest secondary-analysis statements; "Use of artificial intelligence" statement added (end matter + Method); supplement headings de-duplicated (`13 S13.` -> `S13.`); Figure 3 "singer-relative" annotation removed; Figure 5a 0.5 dashed line removed (panel b kept); Figure 1 kept as the approved image per user decision.

**GitHub sync list (repo Eimy-san/vocalset-validity is stale; push before or at submission):**
1. Replace/remove `code/official_split_results.json` — its `official_MERTstats2304_logreg` key mislabels the w2v2-base value 0.58147 as MERT; the fixed grid lives in `code/multi_checkpoint_results.json` (MERT-95M official = 0.71991). Mark the old file deprecated in the README changelog.
2. Update README from the two-checkpoint version to the nine-checkpoint grid + GTSinger + paired-dynamics description; ledger pointer to the latest entries.
3. Push new results: `dynamics_results_v2.json`, `mert_verify_report.json`, `dynamics_v2.py`, `mert_verify.py`, updated `make_figures.py`/`make_figure_checkpoints.py`, revised manuscript PDFs, S13–S15-equivalent supplement PDF, and the sow-mapping audit note.
4. State in the README how the 2,687 manifest rows map to distributed waveforms (sow mapping) so the exclusion story is reproducible.
5. License decision still pending (README placeholder) — required before public claim in data availability.

**Package state (this folder):** hssc_main.pdf 33 pp (0 undefined, 0 overfull; abstract 217 words; body ≤ 8,000 words by the 4-section count), Supplementary_Information.pdf 14 pp (0 undefined, 0 overfull), figures Figure1.png (approved image), Figure2/3/5.pdf regenerated 2026-12-19, cover letter unchanged (numbers still consistent).


## Final-review round (GPT_Review_2.md, 2026-12-19 late) — FROZEN

- **arepggios defect fixed in partner matching** (f2, 10 fast-articulated forte takes recovered): S16 now 323 eligible — self 0.895 / other 0.811 (matches GPT's independent recompute exactly); §3.4 numbers updated; defect documented in S13 intro + README data-quality note 2.
- S13a/S13c/S13d references replaced by rendered numbers **S13/S14/S15/S16** (supplement intro).
- §2.4 singer-ID wording: identity decoded for **known singers** on held-out technique categories (VocalSet) / held-out songs (GTSinger, 5–17 songs/singer).
- §4.5 paired-ranking attribution scoped to "across the tested feature sets, highest from the RMS-level battery variant".
- Abstract + §4.1 ranking-stability claim scoped to the **music-domain advantage over the handcrafted battery** (MERT-internal swap acknowledged).
- Ethics declaration rewritten per corpus: GTSinger consent documented (CC BY-NC-SA 4.0); VocalSet/Annotated-VocalSet releases carry no separate consent statement we had access to; secondary analysis confined to redistributed recordings/metadata.
- **Dual corresponding authors**: Yi Wang (ywang20@ed.ac.uk) + Jingze Li (jingzeli@whu.edu.cn).
- Figure 1 music-notation detail: waived by the authors (kept as-is).
- Body trimmed to **8,049 words** (headings + citations + inline math counted) vs HSSC "approximately 8,000"; abstract 217 words.
- Main PDF: 32 pp, 0 overfull, 0 undefined. Supplement: 14 pp, 0/0.
- **Flat submission zip** `hssc-manuscript.zip`: manuscript.tex + Figure1.png + Figure2.pdf(info) + Figure3.pdf(per-class) + Figure4.pdf(protocol) + Figure5.pdf(checkpoints) — no subfolders, no underscores, figure file names match rendered numbers; independently compiled clean (32 pp). Supplementary submitted as separate PDF.
- **GitHub synced** (commits e821ef4, bcdfffd, 06224c3, 296bffc): all result JSONs (incl. dynamics_results_v2, mert_verify_report, multi_checkpoint, gtsinger_results), 11 new/updated scripts, updated README (4 data-quality notes), ledger; mislabeled `official_split_results.json` removed.


## Editorial polish round (author instruction, 2026-12-19 night)

- 60 em-dash constructions removed across the four sections (0 remain in section sources).
- Defensive and internal-engineering phrasing removed: MusicFM/music2vec note reworded as a scope statement; duplicated-column rationale softened to reproducibility framing; "deliberately" hedges dropped.
- **Captions restored under every in-text figure** (build script now keeps \caption in place) while the end-of-paper Figure legends list is retained for HSSC compliance.
- **Keywords added** after the abstract (6 terms, UK spelling).
- **Use-of-AI statement removed** from the end matter and the "Use of AI tools" paragraph removed from Method; no AI-usage content remains in the paper.
- **Data and Code availability merged** into a single Data availability statement (journal system has one data declaration).
- **Consent for publication** and **Acknowledgements** added, both "Not applicable."
- Body count **7,997 words** (4-section count, headings + citations + math included); abstract 217 words; main 32 pp, 0 overfull, 0 undefined; supplement 14 pp, 0/0.
- Citation audit: every figure (1-5), every main table (1-4), and every supplementary table (S1-S16) is cited in the main text; whole figures, not single panels only (panel cites are additive).
- Submission zip rebuilt and independently compiled (32 pp clean); package + PDFs pushed to GitHub (edbd2a1).
