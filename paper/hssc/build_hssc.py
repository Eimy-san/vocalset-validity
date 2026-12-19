#!/usr/bin/env python3
"""Assemble paper/hssc/hssc_main.tex (HSSC submission, single self-contained TeX)."""

import re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # paper/
SEC = ROOT / "hssc" / "sections"

# ---------------------------------------------------------------- citations
CITE = {
    "silas2024singing": "Silas et al., 2024",
    "sharma2020nhss": "Sharma et al., 2020",
    "livingstone2018ryerson": "Livingstone and Russo, 2018",
    "bruder2025covox": "Bruder and Larrouy-Maestri, 2025",
    "mai2025highquality": "Mai et al., 2025",
    "wilkins2018vocalset": "Wilkins et al., 2018",
    "faghih2022annotatedvocalset": "Faghih and Timoney, 2022",
    "baevski2020wavvec": "Baevski et al., 2020",
    "yakura2022selfsupervised": "Yakura et al., 2022",
    "li2023mert": "Li et al., 2023",
    "gupta2022deep": "Gupta et al., 2022",
    "guo2025techsinger": "Guo et al., 2025",
    "gu2025singnet": "Gu et al., 2025",
    "xu2022paralinguistic": "Xu et al., 2022",
    "kapoor2023leakage": "Kapoor and Narayanan, 2023",
    "degrave2021radiographic": "DeGrave et al., 2021",
    "mokkink2010cosmin": "Mokkink et al., 2010",
    "lin2025from": "Lin, 2026",
    "eyben2015geneva": "Eyben et al., 2016",
    "hsu2021hubert": "Hsu et al., 2021",
    "chen2022wavlm": "Chen et al., 2022",
    "conneau2020xlsr": "Conneau et al., 2021",
    "zhang2024gtsinger": "Zhang et al., 2025",
    "kane2013validating": "Kane, 2013",
    "yuan2023marble": "Yuan et al., 2023",
}

REFERENCES = r"""\section*{References}
\sloppy

Baevski A, Zhou H, Mohamed A, Auli M (2020) wav2vec 2.0: a framework for self-supervised learning of speech representations. Advances in Neural Information Processing Systems 33:12449--12460.

Bruder C, Larrouy-Maestri P (2025) CoVox: a dataset of contrasting vocalizations. Behavior Research Methods 57:142. https://doi.org/10.3758/s13428-025-02664-9

Chen S, Wang C, Chen Z, et al (2022) WavLM: large-scale self-supervised pre-training for full stack speech processing. IEEE Journal of Selected Topics in Signal Processing 16:1505--1518. https://doi.org/10.1109/jstsp.2022.3188113

Conneau A, Baevski A, Collobert R, Mohamed A, Auli M (2021) Unsupervised cross-lingual representation learning for speech recognition. Interspeech 2021:2426--2430. https://doi.org/10.21437/interspeech.2021-329

DeGrave AJ, Janizek JD, Lee S-I (2021) AI for radiographic COVID-19 detection selects shortcuts over signal. Nature Machine Intelligence 3:610--619. https://doi.org/10.1038/s42256-021-00338-7

Eyben F, Scherer KR, Schuller BW, et al (2016) The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. IEEE Transactions on Affective Computing 7:190--202. https://doi.org/10.1109/taffc.2015.2457417

Faghih B, Timoney J (2022) Annotated-VocalSet: a singing voice dataset. Applied Sciences 12:9257. https://doi.org/10.3390/app12189257

Gu Y, Wang C, Zhang J, et al (2025) SingNet: towards a large-scale, diverse, and in-the-wild singing voice dataset. arXiv:2505.09325. https://arxiv.org/abs/2505.09325

Guo W, Zhang Y, Pan C, et al (2025) TechSinger: technique controllable multilingual singing voice synthesis via flow matching. arXiv:2502.12572. https://arxiv.org/abs/2502.12572

Gupta C, Li H, Goto M (2022) Deep learning approaches in topics of singing information processing. IEEE/ACM Transactions on Audio, Speech, and Language Processing 30:2422--2451. https://doi.org/10.1109/taslp.2022.3190732

Hsu W-N, Bolte B, Tsai Y-HH, Lakhotia K, Salakhutdinov R, Mohamed A (2021) HuBERT: self-supervised speech representation learning by masked prediction of hidden units. IEEE/ACM Transactions on Audio, Speech, and Language Processing 29:3451--3460. https://doi.org/10.1109/taslp.2021.3122291

Kane MT (2013) Validating the interpretations and uses of test scores. Journal of Educational Measurement 50:1--73. https://doi.org/10.1111/jedm.12000

Kapoor S, Narayanan A (2023) Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4:100804. https://doi.org/10.1016/j.patter.2023.100804

Li Y, Yuan R, Zhang G, et al (2023) MERT: acoustic music understanding model with large-scale self-supervised training. arXiv:2306.00107. https://arxiv.org/abs/2306.00107

Lin Z (2026) From prompts to constructs: a dual-validity framework for large language model research in psychology. Annual Review of Psychology. https://doi.org/10.1146/annurev-psych-100925-034807

Livingstone SR, Russo FA (2018) The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): a dynamic, multimodal set of facial and vocal expressions in North American English. PLoS ONE 13:e0196391. https://doi.org/10.1371/journal.pone.0196391

Mai J, Ji J, Xing X, et al (2025) MNV-17: a high-quality performative Mandarin dataset for nonverbal vocalization recognition in speech. arXiv:2509.18196. https://arxiv.org/abs/2509.18196

Mokkink LB, Terwee CB, Knol DL, et al (2010) The COSMIN checklist for evaluating the methodological quality of studies on measurement properties: a clarification of its content. BMC Medical Research Methodology 10:22. https://doi.org/10.1186/1471-2288-10-22

Sharma B, Gao X, Vijayan K, Tian X, Li H (2020) NHSS: a speech and singing parallel database. arXiv:2012.00337. https://arxiv.org/abs/2012.00337

Silas S, M\"ullensiefen D, Kopiez R (2024) Singing Ability Assessment: development and validation of a singing test based on item response theory and a general open-source software environment for singing data. Behavior Research Methods 56:4358--4384. https://doi.org/10.3758/s13428-023-02188-0

Wilkins J, Seetharaman P, Wahl G, Pardo B (2018) VocalSet: a singing voice dataset. Zenodo. https://doi.org/10.5281/zenodo.1442513

Xu Y, Wang W, Cui H, Xu M, Li M (2022) Paralinguistic singing attribute recognition using supervised machine learning for describing the classical tenor solo singing voice in vocal pedagogy. EURASIP Journal on Audio, Speech, and Music Processing 2022:8. https://doi.org/10.1186/s13636-022-00240-z

Yakura H, Watanabe K, Goto M (2022) Self-supervised contrastive learning for singing voices. IEEE/ACM Transactions on Audio, Speech, and Language Processing 30:1614--1623. https://doi.org/10.1109/taslp.2022.3169627

Yuan R, Ma Y, Li Y, et al (2023) MARBLE: music audio representation benchmark for universal evaluation. Advances in Neural Information Processing Systems 36:39626--39647. https://doi.org/10.52202/075280-1722

Zhang Y, Pan C, Guo W, et al (2025) GTSinger: a global multi-technique singing corpus with realistic music scores for all singing tasks. arXiv:2409.13832. https://arxiv.org/abs/2409.13832
"""

LEGENDS = r"""\section*{Figure legends}

\noindent\textbf{Figure 1.} Study design. (a) VocalSet pathway: 20 professional singers, 2{,}687 labelled recordings and 17 technique categories evaluated under singer-disjoint protocols (singer-grouped five-fold cross-validation, the official 15/5 split, and 60 repeated five-singer splits); the engraved $f$/$p$ motif illustrates the singer-relative dynamic contrast (slow legato, forte vs.\ piano). (b) GTSinger pathway: 11 singers, 3{,}254 utterances and two same-song binary contrasts (breathy vs.\ control, vibrato vs.\ control) evaluated under singer-grouped cross-validation and language-group transfer; classifiers were fitted separately on each corpus. Both pathways draw on the same nine frozen encoders (seven speech-domain, two music-domain); the VocalSet arm additionally uses a 34-dimensional handcrafted battery and a log-mel spectrogram CNN. (c) The evaluation logic as schematic splits: predicting technique while holding out singers (rows, teal) versus predicting singer identity while holding out techniques or songs (columns, copper).

\medskip
\noindent\textbf{Figure 2.} Technique information versus singer information. For each feature set (logistic-regression head), the filled marker shows technique \uar{} under singer-grouped five-fold cross-validation and the open marker shows singer-identity \uar{} under technique-grouped five-fold cross-validation, in which identity is decoded on recordings of held-out technique categories. The two tasks differ in class granularity (17 vs.\ 20) and fold definition; the plot therefore contrasts capacity profiles rather than placing the two scores on a common scale.

\medskip
\noindent\textbf{Figure 3.} Per-class recall for \feat{} (gray) and \mert{} statistics (teal) with exact 95\% Clopper--Pearson intervals, pooled across singer-grouped CV folds (logistic-regression head). Classes are sorted by \feat{} recall. \mert{} improved on 16 of 17 classes; the sole decline (SpeakInRhythm, $n=20$) has strongly overlapping intervals. The singer-relative dynamic contrast Slow\_Legato\_Forte remains the weakest cell for both representations.

\medskip
\noindent\textbf{Figure 4.} Protocol robustness of the \mert{} advantage. (a) Each point is one of 60 random five-singer test splits; \mert{} statistics exceed \feat{} on every split (all points above the identity line). (b) The paired difference $\Delta$ has mean $+0.098$ ($\mathit{SD}=0.029$, range $[+0.045,+0.151]$); 57 of 60 splits exceed $+0.05$.

\medskip
\noindent\textbf{Figure 5.} Checkpoint generality and cross-corpus evaluation. (a) VocalSet checkpoint grid: singer-grouped cross-validation \uar{} (17 classes) for the handcrafted battery, seven speech-domain checkpoints, and two music-domain checkpoints; circles mark the logistic-regression head, squares the MLP head; the dotted line marks the handcrafted battery. (b) GTSinger: instructed-technique vs.\ control detection \uar{} for the nine checkpoints under singer-grouped cross-validation (bars; lighter = breathy, darker = vibrato; bar colour = pre-training domain) with transfer scores overlaid (open circles = train European-language singers, test Asian-language singers; filled circles = the reverse).
"""

STATEMENTS = r"""\section*{Data availability}

The VocalSet corpus (Zenodo record 1442513) and the Annotated-VocalSet annotations (Zenodo record 7061507) analysed during the current study are publicly available in the Zenodo repository, https://doi.org/10.5281/zenodo.1442513 and https://doi.org/10.5281/zenodo.7061507. The GTSinger corpus used for the external validation study is publicly available via the Hugging Face repository (AaronZ345/GTSinger, https://huggingface.co/datasets/AaronZ345/GTSinger) under the CC BY-NC-SA 4.0 licence. The derived feature tables, per-fold predictions, and all result files backing every number reported in the paper are included in the study's public repository, https://github.com/Eimy-san/vocalset-validity.

\section*{Code availability}

All analysis code, feature-extraction scripts, and the append-only experiment ledger documenting every pipeline decision are publicly available at https://github.com/Eimy-san/vocalset-validity. No restrictions apply.

\section*{Ethics declaration}

This study is a secondary analysis of publicly released research corpora (VocalSet; Annotated-VocalSet; GTSinger). The authors collected no new human-participant data and contacted no participants; no additional ethical approval was sought for this secondary analysis. The three corpora differ in how their releases document participant consent. GTSinger is distributed under the CC BY-NC-SA 4.0 licence, and its corpus publication states that the recordings were collected from professional singers with their informed consent. The VocalSet and Annotated-VocalSet releases are distributed via Zenodo for research reuse; the documentation accompanying these releases that we had access to does not include a separate participant-consent statement, and this study therefore confines its use to the redistributed recordings and metadata. The authors had access only to the redistributed research versions and to no personally identifying information beyond the corpus metadata.

\section*{Use of artificial intelligence}

AI-based language models were used to assist with code development and review, literature search, and manuscript drafting and editing, as described in the Method section. All reported numbers were generated by the versioned analysis pipelines and read from their recorded output files. The authors verified all AI-assisted content and take full responsibility for the work.

\section*{Author contributions}

Y.W. and C.S. contributed equally to this work and share first authorship; both contributed to conceptualization, methodology, software, investigation, formal analysis, data curation, visualization, and writing of the original draft. J.Z.L. supervised the project, contributed to the interpretation of the results, and revised the manuscript. All authors read and approved the final manuscript.

\section*{Competing interests}

The authors declare no competing interests.

\section*{Funding}

This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.
"""

PREAMBLE = r"""\documentclass[12pt]{article}
\usepackage[margin=1in,headheight=15pt]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{float}
\usepackage{multirow}
\usepackage{caption}
\usepackage{placeins}
\usepackage{microtype}
\usepackage{setspace}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\usepackage{fancyhdr}
\captionsetup{font=small,labelfont=bf}
\onehalfspacing
\pagestyle{fancy}
\fancyhf{}
\fancyhead[R]{\thepage}
\renewcommand{\headrulewidth}{0pt}
\fancypagestyle{plain}{%
  \fancyhf{}%
  \fancyhead[R]{\thepage}%
  \renewcommand{\headrulewidth}{0pt}}

\newcommand{\uar}{\textsc{uar}}
\newcommand{\feat}{\textsc{hc34}}
\newcommand{\featrms}{\textsc{hc34-rms}}
\newcommand{\mert}{\textsc{mert}}
\newcommand{\wv}{\textsc{wav2vec}}

\title{Measurement validity of automated vocal-technique assessment: a singer-disjoint evaluation for singing pedagogy}
\author{%
  Yi Wang$^{1,\dagger,*}$ \quad
  Chen Shao$^{2,\dagger}$ \quad
  Jingze Li$^{3,*}$\\[6pt]
  \small $^{1}$University of Edinburgh, United Kingdom\\
  \small $^{2}$Saint Petersburg Conservatory, Russia\\
  \small $^{3}$Wuhan University, China\\[8pt]
  \small\upshape $\dagger$\,These authors contributed equally to this work.\\[2pt]
  \small $^{*}$\,Corresponding authors.\\[1pt]
  \small Correspondence: Yi Wang, \texttt{ywang20@ed.ac.uk}; Jingze Li, \texttt{jingzeli@whu.edu.cn}.%
}
\date{}

\begin{document}
\maketitle
"""


def replace_cites(text: str) -> str:
    def one(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        missing = [k for k in keys if k not in CITE]
        if missing:
            sys.exit(f"citation key missing from map: {missing}")
        parts = sorted(CITE[k] for k in keys)
        return "(" + "; ".join(parts) + ")"

    text = re.sub(r"\\citep\{([^}]*)\}", one, text)
    if re.search(r"\\cite[pt]?\{", text):
        sys.exit("unconverted citation remains")
    return text


def restructure_figures(text: str, legends: list) -> str:
    """Remove \caption{...} from figure envs, insert \refstepcounter before \label."""
    fig_re = re.compile(r"(\\begin\{figure\}.*?\\end\{figure\})", re.S)
    cap_re = re.compile(r"\\caption\{(.*?)\}\s*\n\\label\{([^}]*)\}", re.S)

    def grab(m):
        legends.append((m.group(2), m.group(1)))
        return f"\\refstepcounter{{figure}}\n\\label{{{m.group(2)}}}"

    def block(m):
        return cap_re.sub(grab, m.group(1))

    return fig_re.sub(block, text)


def main():
    legends = []
    abstract = (SEC / "abstract.tex").read_text()
    intro = replace_cites((SEC / "intro.tex").read_text())
    method = replace_cites((SEC / "method.tex").read_text())
    results = replace_cites((SEC / "results.tex").read_text())
    discussion = replace_cites((SEC / "discussion.tex").read_text())

    method = restructure_figures(method, legends)
    results = restructure_figures(results, legends)
    if len(legends) != 5:
        sys.exit(f"expected 5 figure legends, got {len(legends)}")

    body = "\n".join(
        [abstract, intro, method, results, discussion, LEGENDS, REFERENCES, STATEMENTS]
    )
    out = PREAMBLE + body + "\n\\end{document}\n"
    dest = ROOT / "hssc" / "hssc_main.tex"
    dest.write_text(out)
    print(f"wrote {dest} ({len(out.splitlines())} lines; {len(legends)} legends)")

    # crude word count of prose (strip LaTeX commands/environments)
    txt = re.sub(
        r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", " ", body, flags=re.S
    )
    txt = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})*", " ", txt)
    txt = re.sub(r"[{}$%&~^_\\]", " ", txt)
    words = [w for w in txt.split() if any(c.isalpha() for c in w)]
    print(f"approx body word count (excl. tables): {len(words)}")


if __name__ == "__main__":
    main()
