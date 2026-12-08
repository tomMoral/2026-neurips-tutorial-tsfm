"""Add a sources line to each slide that names a model or a benchmark. Run from this folder: python add_sources.py [--write]."""
import re
import sys
from pathlib import Path

PARTS = Path(__file__).parent.parent / "parts"
FILES = ["principles", "architecture", "masking", "training", "covariates", "closing", "backlog"]
# Most specific names first: a match blanks its text before the next pattern runs
NAMES = [
    (r"Chronos-2 and 3", ["chronos2", "chronos3"]), (r"Chronos-Bolt|\bBolt\b", ["chronosbolt"]), (r"Chronos-3", ["chronos3"]),
    (r"Chronos-2", ["chronos2"]), (r"\bChronos\b", ["chronos"]), (r"TimesFM 3", ["timesfm3"]), (r"TimesFM", ["timesfm"]),
    (r"TiRex-2", ["tirex2"]), (r"TiRex", ["tirex"]), (r"\bt0\b", ["t0"]), (r"Timestral", ["timestral"]),
    (r"Toto 2\.0", ["toto2"]), (r"\bToto\b", ["toto"]), (r"Moirai 2\.0", ["moirai2"]), (r"Moirai-MoE", ["moiraimoe"]),
    (r"\bMoirai\b", ["moirai"]), (r"Sundial", ["sundial"]), (r"Kairos", ["kairos"]), (r"Xihe", ["xihe"]),
    (r"\bMoment\b|MOMENT", ["moment"]), (r"\bTTM\b", ["ttm"]), (r"Time-MoE", ["timemoe"]), (r"CauKer", ["cauker"]),
    (r"TabPFN-TS", ["tabpfnts"]), (r"TabICL", ["tabicl2"]), (r"\bTabPFN\b", ["tabpfn"]), (r"TempoPFN", ["tempopfn"]),
    (r"Mamba4Cast", ["mamba4cast"]), (r"GIFT-Eval", ["gifteval"]), (r"fev-bench", ["fevbench"]), (r"\bTIME\b", ["timebench"]),
    (r"Time-LLM", ["timellm"]), (r"LLMTime", ["llmtime"]), (r"\bMAE\b", ["mae"]), (r"\bBERT\b", ["bert"]), (r"Mantis", ["mantis"]),
]


LABELS = {"chronos": "Chronos", "chronos2": "Chronos-2", "chronos3": "Chronos-3", "chronosbolt": "Chronos-Bolt",
          "timesfm": "TimesFM", "timesfm3": "TimesFM 3", "tirex": "TiRex", "tirex2": "TiRex-2", "t0": "t0",
          "timestral": "Timestral", "toto": "Toto", "toto2": "Toto 2.0", "moirai": "Moirai", "moiraimoe": "Moirai-MoE",
          "moirai2": "Moirai 2.0", "sundial": "Sundial", "kairos": "Kairos", "xihe": "Xihe", "moment": "Moment",
          "ttm": "TTM", "timemoe": "Time-MoE", "cauker": "CauKer", "tabpfnts": "TabPFN-TS", "tabicl2": "TabICL",
          "tabpfn": "TabPFN", "tempopfn": "TempoPFN", "mamba4cast": "Mamba4Cast", "gifteval": "GIFT-Eval",
          "fevbench": "fev-bench", "timebench": "TIME", "timellm": "Time-LLM", "llmtime": "LLMTime", "mae": "MAE",
          "bert": "BERT", "mantis": "Mantis", "meyer": "Leakage", "adler": "Calibration", "yehya": "Patch size"}
# Sources a slide relies on without naming them
EXTRA = {"Real data has few covariates": ["t0", "tirex2", "chronos2", "cauker"],
         "Evaluation must keep the training corpus": ["meyer"], "The horizon is filled in one pass": ["adler"],
         "Patches are the tokens": ["timesfm", "yehya"], "Which mask to train with": ["tirex", "moment"]}


def keys_of(slide):
    text = re.sub(r"@cite\{[^}]*\}|@(img|svg|fig|photo)(\[[^\]]*\])?\{[^}]*\}|<[^>]+>", " ", slide)
    keys = []
    for pattern, ks in NAMES:
        if re.search(pattern, text):
            keys += [k for k in ks if k not in keys]
            text = re.sub(pattern, " ", text)
    for prefix, extra in EXTRA.items():
        if f"# {prefix}" in slide:
            keys += [k for k in extra if k not in keys]
    return keys


write = "--write" in sys.argv
for name in FILES:
    path = PARTS / f"{name}.md"
    slides = path.read_text().split("\n---\n")
    for i, slide in enumerate(slides):
        if 'class="sources"' in slide or "@section" in slide:
            continue
        keys = keys_of(slide)
        if not keys:
            continue
        line = '<p class="sources">' + " · ".join(f"{LABELS[k]} @cite{{{k}}}" for k in keys) + "</p>"
        slides[i] = slide.rstrip("\n") + "\n\n" + line + "\n"
        print(f"{name}: {(re.search(r'^# (.*)', slide, re.M) or [None, '?'])[1][:60]} -> {', '.join(keys)}")
    if write:
        path.write_text("\n---\n".join(slides))
