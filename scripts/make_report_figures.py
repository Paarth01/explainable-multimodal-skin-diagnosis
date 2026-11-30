"""Report figure: forest plot of every pre-registered decision (P3, P3b, P4 on development CV; P5 on test).

Reads only committed comparison records (runs/p3_fusion, p3b_backbones, p4_robustness comparisons.json and
runs/p5_test/attempt_1/results.json); nothing is re-evaluated and no test label or lock file is read.
Writes runs/report_figures/ (forest_preregistered.png and .json); refuses to overwrite.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont

from src.training.cv import environment

OUT = ROOT / "runs" / "report_figures"
METRICS = ("balanced_accuracy", "macro_f1")
SESOI = 0.02
SURFACE, INK, INK2, BAND, MARK = "#fcfcfb", "#0b0b0b", "#52514e", "#e9e8e4", "#2a78d6"  # dataviz reference palette
NAMES = {"fusion_image": "image-only", "resnet50/fusion_image": "ResNet-50 image-only",
         "efficientnet_b0/fusion_image": "EfficientNet-B0 image-only"}


def label(a: str, b: str) -> str:
    def short(x):
        x = x.replace("@clean", "")
        name, _, state = x.partition("@joint100_")
        name = NAMES.get(name, NAMES.get(name.replace("dinov2/", ""), name.replace("dinov2/", "")))
        return name, state
    (na, sa), (nb, _) = short(a), short(b)
    return f"{na} vs {nb}" + (f" (all metadata {sa})" if sa else "")


def cv_rows(folder: str, group: str) -> list[dict]:
    d = json.loads((ROOT / "runs" / folder / "comparisons.json").read_text(encoding="utf-8"))
    rows = []
    for key, decision in d["decisions"].items():
        a, b = key.split(" - ")
        r = {"group": group, "label": label(a, b), "decision": decision, "source": f"runs/{folder}/comparisons.json"}
        for m in METRICS:
            c = [c for c in d["comparisons"] if c["a"] == a and c["b"] == b and c["metric"] == m]
            assert len(c) == 1, (folder, key, m)
            r[m] = {k: c[0][k] for k in ("mean_difference", "ci95_low", "ci95_high", "p_holm")}
        rows.append(r)
    return rows


def test_rows() -> list[dict]:
    fams = json.loads((ROOT / "runs/p5_test/attempt_1/results.json").read_text(encoding="utf-8"))["families"]
    titles = {"A": "P5 test, family A: H1", "B": "P5 test, family B: Objective 6", "C": "P5 test, family C: H2"}
    rows = []
    for fam in ("A", "B", "C"):
        for c in fams[fam]:
            a, b = c["comparison"].split(" - ")
            r = {"group": titles[fam], "label": label(a, b), "decision": c["decision"],
                 "source": "runs/p5_test/attempt_1/results.json"}
            for m in METRICS:
                r[m] = {k: c[m][k] for k in ("mean_difference", "ci95_low", "ci95_high", "p_holm")}
            rows.append(r)
    return rows


def draw(rows: list[dict], path: Path) -> None:
    f = lambda s: ImageFont.load_default(size=s)
    font, small, bold = f(14), f(12), f(15)
    lo = min(r[m]["ci95_low"] for r in rows for m in METRICS)
    hi = max(r[m]["ci95_high"] for r in rows for m in METRICS)
    step = 0.05
    x0, x1 = step * (int(lo / step) - (lo < 0)), step * (int(hi / step) + 1)
    label_w, panel_w, gap, dec_w, row_h, top = 470, 330, 40, 120, 24, 70
    groups = list(dict.fromkeys(r["group"] for r in rows))
    height = top + row_h * (len(rows) + len(groups)) + 120
    width = label_w + 2 * panel_w + gap + dec_w + 30
    im = Image.new("RGB", (width, height), SURFACE)
    d = ImageDraw.Draw(im)
    d.text((20, 14), "Pre-registered decisions: difference in balanced accuracy and macro-F1 (95% CI)", fill=INK, font=bold)
    px = [label_w, label_w + panel_w + gap]
    xpos = lambda k, v: px[k] + (v - x0) / (x1 - x0) * panel_w
    y_end = top + row_h * (len(rows) + len(groups))
    for k, m in enumerate(METRICS):
        d.text((px[k], 44), {"balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1"}[m], fill=INK, font=font)
        d.rectangle([xpos(k, -SESOI), top, xpos(k, SESOI), y_end], fill=BAND)
        t = x0
        while t <= x1 + 1e-9:
            x = xpos(k, t)
            d.line([x, y_end, x, y_end + 4], fill=INK2)
            s = f"{t:+.2f}" if abs(t) > 1e-9 else "0"
            d.text((x - d.textlength(s, font=small) / 2, y_end + 6), s, fill=INK2, font=small)
            t += step
        d.line([xpos(k, 0), top, xpos(k, 0), y_end], fill=INK2, width=1)
        d.line([px[k], y_end, px[k] + panel_w, y_end], fill=INK2)
    d.text((px[1] + panel_w + 14, 44), "Decision", fill=INK, font=font)
    y = top
    for g in groups:
        d.text((20, y + 4), g, fill=INK, font=bold)
        y += row_h
        for r in (r for r in rows if r["group"] == g):
            d.text((36, y + 5), r["label"], fill=INK2, font=font)
            cy = y + row_h / 2
            for k, m in enumerate(METRICS):
                lo_, mid, hi_ = (r[m][q] for q in ("ci95_low", "mean_difference", "ci95_high"))
                d.line([xpos(k, lo_), cy, xpos(k, hi_), cy], fill=MARK, width=2)
                d.ellipse([xpos(k, mid) - 4, cy - 4, xpos(k, mid) + 4, cy + 4], fill=MARK, outline=SURFACE, width=2)
            d.text((px[1] + panel_w + 14, y + 5), r["decision"], fill=INK, font=font)
            y += row_h
    notes = ["Development CV (P3, P3b, P4): mean of 5 seed-averaged fold-level differences; 95% CI from the corrected resampled",
             "t-test (df = 4). Test (P5): 15-member ensembles; lesion-grouped paired bootstrap 95% CI. Grey band: +/-0.02, the",
             "smallest effect of interest. CIs are not adjusted for multiplicity; decisions need Holm-corrected significance",
             "with the same sign on BOTH metrics (or both CIs inside the band for \"equivalent\")."]
    for i, n in enumerate(notes):
        d.text((20, y_end + 30 + 17 * i), n, fill=INK2, font=small)
    im.save(path)


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite.")
    rows = (cv_rows("p3_fusion", "P3 CV: H1 (DINOv2)") + cv_rows("p3b_backbones", "P3b CV: Objective 6")
            + cv_rows("p4_robustness", "P4 CV: H2 (reliability masking)") + test_rows())
    OUT.mkdir(parents=True)
    draw(rows, OUT / "forest_preregistered.png")
    (OUT / "forest_preregistered.json").write_text(json.dumps({"environment": environment(), "rows": rows}, indent=1),
                                                   encoding="utf-8")
    print(f"{len(rows)} decisions plotted -> {OUT}")


if __name__ == "__main__":
    main()
