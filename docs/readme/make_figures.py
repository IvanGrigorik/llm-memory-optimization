"""Build the README figure in this folder (1920x1080 PNG, same theme as the slides).

Usage: python3 docs/readme/make_figures.py   (needs google-chrome)
Data: slides/final presentation/data/retime_marlin_round16.json and the run folders under runs/.
"""
import importlib.util
import json
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLIDES = HERE.parent.parent / "slides" / "final presentation"
spec = importlib.util.spec_from_file_location("slides_build", SLIDES / "build.py")
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)


def marlin():
    raw = json.loads((SLIDES / "data" / "retime_marlin_round16.json").read_text())
    rows, geo = [], None
    for key, name in (("m1", "m = 1"), ("m16", "m = 16"), ("m64", "m = 64")):
        a = [statistics.median(r) * 1000 for r in raw[f"{key}/marlin"]]
        b = [statistics.median(r) * 1000 for r in raw[f"{key}/r16"]]
        sp = [x / y for x, y in zip(a, b)]
        geo = sp if geo is None else [g * x for g, x in zip(geo, sp)]
        rows.append((name, sp, f"{statistics.median(a):.1f} → {statistics.median(b):.1f} µs"))
    rows.append(("All three", [g ** (1 / 3) for g in geo], "geometric mean"))
    x, w = 96, 1728
    b = sb.card(x, 216, w, 640, sb.GRAY_BG, "")
    x0, x1, y0, lo_ax, hi_ax = x + 330, x + w - 520, 270, 1.0, 1.12
    px = lambda v: x0 + (x1 - x0) * (v - lo_ax) / (hi_ax - lo_ax)
    s = ""
    for i in range(7):
        t = 1 + 0.02 * i
        s += f"<line x1='{px(t)}' x2='{px(t)}' y1='{y0}' y2='{y0 + 480}' stroke='#d1d5db' stroke-width='2'/>"
        s += f"<text x='{px(t)}' y='{y0 + 516}' text-anchor='middle' font-size='23' fill='{sb.MUTED}'>{t:.2f}×</text>"
    s += f"<line x1='{px(1)}' x2='{px(1)}' y1='{y0 - 8}' y2='{y0 + 480}' stroke='{sb.ORANGE}' stroke-width='4' stroke-dasharray='10 7'/>"
    s += f"<text x='{px(1) + 14}' y='{y0 + 10}' font-size='23' font-weight='700' fill='{sb.ORANGE}' stroke='{sb.GRAY_BG}' stroke-width='6' paint-order='stroke'>Marlin = 1.00×</text>"
    for j, (name, sp, note) in enumerate(rows):
        y = y0 + 80 + j * 105
        med, lo, hi = statistics.median(sp), min(sp), max(sp)
        color = sb.INK if j == 3 else sb.BLUE
        s += f"<text x='{x + 40}' y='{y + 9}' font-size='29' font-weight='700' fill='{sb.INK}'>{name}</text>"
        s += f"<path d='M{px(lo)} {y} H{px(hi)} M{px(lo)} {y - 14} v28 M{px(hi)} {y - 14} v28' stroke='{color}' stroke-width='4' fill='none'/>"
        s += f"<circle cx='{px(med)}' cy='{y}' r='13' fill='{color}' stroke='{sb.GRAY_BG}' stroke-width='3'/>"
        s += f"<text x='{x1 + 50}' y='{y + 2}' font-size='31' font-weight='700' fill='{sb.INK}'>{med:.3f}×</text>"
        s += f"<text x='{x1 + 50}' y='{y + 32}' font-size='21' fill='{sb.MUTED}'>min {lo:.3f} · max {hi:.3f} · {note}</text>"
    b += (f"<div class='abs' style='left:{x}px;top:876px;font-size:23px;color:{sb.MUTED}'>Dot = median of {len(rows[0][1])} alternating repeats "
          "(20 timed launches each); line = min to max. The dashed line is Marlin's own code.</div>")
    return sb.page("Starting from Marlin, the agents made it faster", "W4A16 GEMM, 4,096 → 11,008 layer, RTX 6000 Ada · speedup of the round-16 kernel over Marlin, higher is better", b + sb.overlay(s))


FIGS = {"marlin_round16": marlin}

if __name__ == "__main__":
    for name, make in FIGS.items():
        src = HERE / f"{name}.html"
        src.write_text(make(), encoding="utf-8")
        subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                        "--window-size=1920,1080", f"--screenshot={HERE / (name + '.png')}", src.as_uri()], check=True, capture_output=True, timeout=120)
        src.unlink()
        print("wrote", name + ".png")
