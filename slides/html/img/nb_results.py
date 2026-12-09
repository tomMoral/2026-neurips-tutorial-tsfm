"""Cue slides to the notebook, each with the results of its sections stacked below (down arrow).

Run from this folder: python nb_results.py <executed 01-forecasting.ipynb> [<the same, run with N_COUNTERS > 1>].
Writes img/nb/*.png and parts/cue_<block>.md. With the second notebook, the tables of AVERAGED follow on a slide of their own.
"""
import base64
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT, PARTS = HERE / "nb", HERE.parent / "parts"
BLOCKS = {"a": (0, 3, "the models, a first forecast, an honest score"),
          "b": (4, 5, "decoding on the bikes, and the patch-size question"),
          "c": (6, 10, "covariates, other sites, long history")}
AVERAGED = (3, 6, 8)  # where Bd Sébastopol is not typical of the other streets
SINGLE_DROPPED = (3, 8)  # the 10-street table alone tells the story
MERGED = (6,)  # the 10-street table takes the place of the single-street one, next to its figure
SKIPPED = {(2, 1), (2, 2), (2, 3), (10, 0)}  # (section, output): only the first forecast of §2; the §10 table, its figure tells the same



def read(path):
    """The outputs of each numbered section of an executed notebook, and its N_COUNTERS."""
    nb = json.loads(Path(path).read_text())
    sections, number, n_counters = {}, None, 1
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if m := re.search(r"^N_COUNTERS = (\d+)$", src, re.M):
            n_counters = int(m[1])
        if cell["cell_type"] == "markdown" and (m := re.match(r"## (\d+)\. (.*)", src)):
            number = int(m[1])
            sections[number] = {"title": m[2].strip(), "outputs": []}
        elif cell["cell_type"] == "markdown" and src.startswith("## "):
            number = None
        elif cell["cell_type"] == "code" and number is not None and not src.rstrip().endswith(".head()"):  # a data preview is not a result
            for o in cell.get("outputs", []):
                data = o.get("data", {})
                if "image/svg+xml" in data:
                    sections[number]["outputs"].append(("svg", "".join(data["image/svg+xml"])))
                elif "image/png" in data:
                    sections[number]["outputs"].append(("img", data["image/png"]))
                elif "text/html" in data and "folium" not in "".join(data.get("text/plain", "")):
                    sections[number]["outputs"].append(("table", "".join(data["text/html"])))
    return sections, n_counters


sections, _ = read(sys.argv[1])
averaged, n_counters = read(sys.argv[2]) if len(sys.argv) > 2 else ({}, 1)

OUT.mkdir(exist_ok=True)
for old in [*OUT.glob("*.png"), *OUT.glob("*.svg")]:
    old.unlink()


def anchor(n):
    return re.sub(r"[^a-z0-9 -]", "", f"{n}. {sections[n]['title']}".lower()).replace(" ", "-")


def long(item):
    return item[0] == "table" and item[1].count("<tr") > 14


def wide(item):
    """A figure more than 3.5 times wider than tall, from the size matplotlib writes in its SVG."""
    m = re.search(r'<svg[^>]*width="([\d.]+)pt"[^>]*height="([\d.]+)pt"', item[1])
    return bool(m) and float(m[1]) > 3.5 * float(m[2])


def render(n, item, k):
    kind, value = item
    if kind == "table":
        return f'<div class="nb-table{" long" if long(item) else ""}">\n\n{value}\n\n</div>'
    if kind == "svg":
        path = OUT / f"s{n:02d}_{k}.svg"
        path.write_text(value)
    else:
        path = OUT / f"s{n:02d}_{k}.png"
        path.write_bytes(base64.b64decode(value))
    return f"@img[height=440px, center]{{img/nb/{path.name}}}"


for block, (first, last, topic) in BLOCKS.items():
    slides = [f'<!-- .slide: class="nb-cue" -->\n\n<div class="play">▶</div>\n\n## Now, in practice\n\n'
              f'[Notebook 01-forecasting, §{first}–{last}](nb:{anchor(first)}): {topic}\n\n'
              f'@tiny{{@muted{{Results of the notebook run below ↓}}}}']
    for n in range(first, last + 1):
        outputs = [] if n in SINGLE_DROPPED and n in averaged else sections[n]["outputs"]
        title = sections[n]["title"]
        if n in MERGED and n in averaged:
            table = next(item for item in averaged[n]["outputs"] if item[0] == "table")
            outputs = [table if item[0] == "table" else item for item in outputs]
            title += f", over {n_counters} streets"
        k = 0
        while k < len(outputs):
            if (n, k) in SKIPPED:
                k += 1
                continue
            # A table next to its figure share one slide
            pair = outputs[k:k + 2]
            if len(pair) == 2 and {p[0] for p in pair} == {"svg", "table"} and not any(map(long, pair)) and wide(next(p for p in pair if p[0] == "svg")):
                # A wide figure goes under its table, at full width
                body = render(n, pair[0], k).replace("440px", "220px") + "\n\n" + render(n, pair[1], k + 1).replace("440px", "280px")
                k += 2
            elif len(pair) == 2 and {p[0] for p in pair} in ({"img", "table"}, {"svg", "table"}) and not any(map(long, pair)):
                body = "@cols[1fr 1fr]{\n" + render(n, pair[0], k).replace("440px", "400px") + "\n}{\n" + render(n, pair[1], k + 1).replace("440px", "400px") + "\n}"
                k += 2
            else:
                body = render(n, outputs[k], k)
                k += 1
            slides.append(f'<!-- .slide: class="nb-result" -->\n\n# [§{n}](nb:{anchor(n)}) {title}\n\n{body}')
        if n in AVERAGED and n in averaged and n not in MERGED:
            table = next(item for item in averaged[n]["outputs"] if item[0] == "table")
            slides.append(f'<!-- .slide: class="nb-result" -->\n\n# [§{n}](nb:{anchor(n)}) {sections[n]["title"]}, over {n_counters} streets\n\n'
                          f'{render(n, table, 0)}')
    (PARTS / f"cue_{block}.md").write_text("\n\n--\n\n".join(slides) + "\n")
    print(block, len(slides) - 1, "result slides")
