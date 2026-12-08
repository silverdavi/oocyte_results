"""Generate Keynote-paste-ready RTF files for each poster section.

Workflow: open any .rtf in TextEdit -> Cmd-A, Cmd-C -> paste into a Keynote text box.
Bold and bullets are preserved; font + size inherit from the destination text box.
"""

from pathlib import Path

OUT = Path("/Users/davidsilver/dev/papers/oocyte_results/aspire_poster/copy")
OUT.mkdir(parents=True, exist_ok=True)


def rtf(body: str) -> str:
    header = (
        r"{\rtf1\ansi\ansicpg1252\deff0"
        r"{\fonttbl{\f0\fnil\fcharset0 Helvetica;}}"
        r"{\colortbl;\red0\green0\blue0;\red80\green60\blue160;}"
        r"\f0\pard\sa200\sl276\slmult1 "
    )
    return header + body + "}"


def b(s: str) -> str:
    """Bold run."""
    return r"{\b " + s + r"}"


def bullet(s: str) -> str:
    r"""Unicode bullet + tab + content + paragraph break."""
    return r"\u8226?\tab " + s + r"\par "


def para(*chunks: str) -> str:
    """Paragraph (chunks joined, ends with \par)."""
    return "".join(chunks) + r"\par "


def blank() -> str:
    return r"\par "


def em() -> str:
    return r"\u8212?"


def endash() -> str:
    return r"\u8211?"


# -- Section bodies ------------------------------------------------------

background = rtf(
    para(b(r"\fs56 BACKGROUND"))
    + blank()
    + para(
        "ART counselling relies on population averages that ignore patient-level "
        "variability in ovarian reserve and oocyte quality."
    )
    + blank()
    + para("We built a ", b("two-part decision-support system"), ":")
    + blank()
    + bullet(b("Parametric IVF calculator") + " " + em() + " personalises cycle outcomes")
    + bullet(
        b("Vision Transformer (ViT) oocyte-selection model")
        + " "
        + em()
        + " ranks individual oocytes by blastulation potential"
    )
)

methods = rtf(
    para(b(r"\fs56 METHODS"))
    + blank()
    + para(
        b("Calculator (Part 1)."),
        " Transparent mathematical model simulating the full cycle: ",
        "retrieval ",
        r"\u8594?",
        " freeze ",
        r"\u8594?",
        " thaw ",
        r"\u8594?",
        " fertilisation ",
        r"\u8594?",
        " embryo ",
        r"\u8594?",
        " implantation ",
        r"\u8594?",
        " live birth.",
    )
    + para(
        "Inputs: age, AMH (age-adjusted percentile), optional AFC (ORPI), "
        "BMI, ethnicity, PCOS/endometriosis. Outputs multi-cycle projections (1",
        endash(),
        "3 cycles).",
    )
    + blank()
    + para(
        b("Oocyte-selection AI (Part 2)."),
        " ViT-Base/16 (86 M params) trained on ",
        b("702 post-ICSI oocyte images"),
        " (Gomez et al. 2022) to predict blastulation.",
    )
    + para(
        b("8-fold stratified cross-validation"),
        "; compared against random, majority-class, and label-shuffle baselines.",
    )
)

results = rtf(
    para(b(r"\fs56 RESULTS"))
    + blank()
    + para(
        b("Calculator (Part 1)."),
        " Produces interpretable, patient-specific cycle projections and stage-by-stage attrition.",
    )
    + bullet(
        "Example (age 38, normal AMH): "
        + b("13" + endash() + "15 eggs / cycle")
        + " " + em() + " "
        + b("58% cumulative live birth over 3 cycles")
    )
    + blank()
    + para(
        b("Oocyte-selection AI (Part 2)."),
        " Statistically significant vs. all baselines (p < 0.001).",
    )
    + bullet(b("Pearson r = 0.42") + " (predicted vs. true blastulation score)")
    + bullet(b("AUC = 0.655") + r"  \u8226?  " + b("Accuracy = 71.1%"))
    + bullet(b("Sensitivity = 97.6%") + " " + em() + " minimises rejection of viable oocytes")
)

conclusions = rtf(
    para(b(r"\fs56 CONCLUSIONS"))
    + blank()
    + bullet(
        b("Dual-model framework")
        + " combines transparent cycle simulation with objective, image-based oocyte ranking."
    )
    + bullet(
        "Calculator improves counselling; ViT adds reproducible oocyte-selection support."
    )
    + bullet(
        b("97.6% sensitivity") + " is clinically critical: avoids discarding viable oocytes."
    )
    + bullet(
        "Honest, interpretable performance suitable for responsible clinical deployment."
    )
)

title_block = rtf(
    para(
        b(r"\fs96 Data-Driven ART Counseling:"),
    )
    + para(
        b(r"\fs96 Integrating Oocyte Quality Assessment with Personalized Cycle Predictions"),
    )
    + blank()
    + para(
        r"\fs48 ",
        b("Shawn Li"),
        r"\super 1*\nosupersub  \u183?  ",
        b("Gilad Rave"),
        r"\super 2\nosupersub  \u183?  ",
        b("David H. Silver"),
        r"\super 1\nosupersub ",
    )
    + para(
        r"\fs40\i\super 1\nosupersub\i0  Rhea Fertility / GenPrime, Singapore  \u183?  "
        r"\super 2\nosupersub  Rhea Labs, Rhea Fertility, Haifa, Israel"
    )
    + para(r"\fs32\i *Presenting author  \u183?  Corresponding: david.silver@rhea-fertility.com\i0 ")
)


FILES = {
    "01_title_authors.rtf": title_block,
    "02_background.rtf": background,
    "03_methods.rtf": methods,
    "04_results.rtf": results,
    "05_conclusions.rtf": conclusions,
}

for name, content in FILES.items():
    path = OUT / name
    path.write_text(content, encoding="utf-8")
    print(f"Wrote {path.name}  ({len(content)} chars)")
