"""Render the project slides as 1920x1080 PNGs (slides/NN_name.png) with headless Chrome.

    python3 scripts/make_slides.py

Numbers come from the saved runs: checkpoint.json (in-loop paired speedup vs baseline), best/torch_comparison.json
(memory suite 2) and best/gemm_comparison.json (GEMM shapes). When a cell has several runs, the latest is used.
"""
import glob
import html
import json
import math
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "slides"
CHROME = "google-chrome"

# Reference categorical palette (dataviz skill, light mode), fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, MUTED, LINE, SURFACE, PANEL = "#0b0b0b", "#52514e", "#8a8984", "#e4e3de", "#fcfcfb", "#f3f2ee"

CSS = f"""
@font-face {{ font-family: Inter; src: local('Inter'); }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: 1920px; height: 1080px; overflow: hidden; }}
body {{ background: {SURFACE}; color: {INK}; font-family: Inter, 'Noto Sans', sans-serif; padding: 72px 96px 0 96px;
        position: relative; }}
h1 {{ font-size: 54px; font-weight: 700; letter-spacing: -0.5px; }}
.sub {{ font-size: 26px; color: {INK2}; margin-top: 10px; }}
.foot {{ position: absolute; left: 96px; right: 96px; bottom: 34px; display: flex; justify-content: space-between;
         font-size: 18px; color: {MUTED}; border-top: 1px solid {LINE}; padding-top: 14px; }}
.mono {{ font-family: 'DejaVu Sans Mono', monospace; }}
.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 26px 28px; }}
.pill {{ display: inline-block; font-size: 17px; font-weight: 600; padding: 4px 12px; border-radius: 999px; }}
table {{ border-collapse: collapse; }}
th {{ text-align: left; font-weight: 600; color: {INK2}; }}
td, th {{ padding: 10px 14px; border-bottom: 1px solid {LINE}; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
pre {{ font-family: 'DejaVu Sans Mono', monospace; white-space: pre; }}
"""


def page(number, title, sub, body, extra_css=""):
    head = f"<h1>{title}</h1>" + (f'<div class="sub">{sub}</div>' if sub else "")
    foot = (f'<div class="foot"><span>memopt · LLM agents for memory-aware CUDA kernel optimization</span>'
            f'<span>{number}</span></div>') if number else ""
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}{extra_css}</style></head><body>{head}{body}{foot}</body></html>"


# ---------------------------------------------------------------- data

def latest_runs(pattern):
    runs = {}
    for path in sorted(glob.glob(str(ROOT / "runs" / pattern))):
        run = Path(path)
        state = json.loads((run / "internal/checkpoint.json").read_text())
        if state["status"] != "complete":
            continue
        config = state["config"]
        model = "Haiku 5.5" if "haiku" in config["model"]["model_id"] else "DeepSeek V4.1"
        method = config.get("method", "two_agent")
        if method == "single_agent":
            method = "single" if config.get("strategy_guidance", {}).get("show_catalog", True) else "single_nocat"
            if config["mode"] != "profiler_guided":
                method += "_noprof"
        key = (state["spec"]["id"], model, method)
        runs[key] = (run, state)  # sorted by timestamp, so the latest wins
    return runs


def loop_speedup(state):
    return state["rounds"][state["best"]].get("speedup_vs_baseline") or 1.0


# ---------------------------------------------------------------- charts (static SVG)

def bar_chart(categories, series, width, height, log=False, ymax=None, fmt="{:.2f}×", label_series=None,
              ref_line=None, ylabel="", sublabels=None):
    """Grouped vertical bars. series = [(name, color, [values])]. One y-axis."""
    left, right, top, bottom = 80, 20, 30, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    values = [v for _, _, vs in series for v in vs if v is not None]
    ymax = ymax or max(values) * 1.15
    ymin = 0.5 if log else 0.0

    def y(v):
        if log:
            return top + plot_h * (1 - (math.log10(v) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin)))
        return top + plot_h * (1 - v / ymax)

    out = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" font-family="Inter">']
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100) if ymin <= t <= ymax] if log else \
        [ymax / 5 * i for i in range(6)]
    for t in ticks:
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{LINE}" stroke-width="1"/>')
        label = (f"{t:g}×" if log else f"{t:.0f}")
        out.append(f'<text x="{left - 12}" y="{y(t) + 6:.1f}" font-size="18" fill="{MUTED}" text-anchor="end">{label}</text>')
    if ylabel:
        out.append(f'<text transform="translate(18,{top + plot_h / 2}) rotate(-90)" font-size="18" fill="{INK2}" '
                   f'text-anchor="middle">{ylabel}</text>')
    if ref_line:
        value, text = ref_line
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(value):.1f}" y2="{y(value):.1f}" stroke="{INK2}" '
                   f'stroke-width="2" stroke-dasharray="6 5"/>')
        if text:
            out.append(f'<text x="{width - right - 4}" y="{y(value) - 8:.1f}" font-size="17" fill="{INK2}" '
                       f'text-anchor="end">{text}</text>')
    group_w = plot_w / len(categories)
    bar_w = min(54, (group_w * 0.78) / len(series))
    gap = 2
    base = y(ymin) if log else y(0)
    for ci, cat in enumerate(categories):
        gx = left + group_w * ci + (group_w - (bar_w + gap) * len(series)) / 2
        for si, (name, color, vs) in enumerate(series):
            v = vs[ci]
            if v is None:
                continue
            x = gx + si * (bar_w + gap)
            yt = y(v)
            h = base - yt
            r = min(4, h / 2)
            out.append(f'<path d="M{x:.1f},{base:.1f} V{yt + r:.1f} Q{x:.1f},{yt:.1f} {x + r:.1f},{yt:.1f} '
                       f'H{x + bar_w - r:.1f} Q{x + bar_w:.1f},{yt:.1f} {x + bar_w:.1f},{yt + r:.1f} V{base:.1f} Z" '
                       f'fill="{color}"/>')
            if label_series is None or name in label_series:
                out.append(f'<text x="{x + bar_w / 2:.1f}" y="{yt - 8:.1f}" font-size="16" font-weight="600" '
                           f'fill="{INK}" text-anchor="middle">{fmt.format(v)}</text>')
        out.append(f'<text x="{left + group_w * (ci + 0.5):.1f}" y="{base + 34:.1f}" font-size="20" fill="{INK}" '
                   f'text-anchor="middle" class="mono">{html.escape(cat)}</text>')
        if sublabels:
            out.append(f'<text x="{left + group_w * (ci + 0.5):.1f}" y="{base + 60:.1f}" font-size="16" fill="{INK2}" '
                       f'text-anchor="middle">{html.escape(sublabels[ci])}</text>')
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{base:.1f}" y2="{base:.1f}" stroke="{INK2}" stroke-width="1.5"/>')
    out.append("</svg>")
    return "".join(out)


def legend(items):
    return '<div style="display:flex;gap:28px;font-size:20px;color:%s">' % INK2 + "".join(
        f'<span style="display:flex;align-items:center;gap:8px"><span style="width:18px;height:18px;border-radius:4px;'
        f'background:{c}"></span>{html.escape(n)}</span>' for n, c in items) + "</div>"


# ---------------------------------------------------------------- slides

def slide_title():
    body = f"""
<div style="position:absolute;left:96px;right:96px;top:250px">
  <div class="pill" style="background:{PANEL};color:{INK2};font-size:22px">CS395T · Fall 2026 · Group 7</div>
  <div style="font-size:84px;font-weight:700;letter-spacing:-1.5px;line-height:1.05;margin-top:34px">
    LLM Agents for Memory-Aware<br>CUDA Kernel Optimization</div>
  <div style="font-size:34px;color:{INK2};margin-top:30px">memopt: profile-guided Finder → Fixer → Controller loop,
    with a catalog of memory-optimization strategies</div>
  <div style="display:flex;gap:16px;margin-top:56px">
    <span class="pill" style="background:#e8f0fb;color:{BLUE};font-size:22px">16 kernels</span>
    <span class="pill" style="background:#e8f0fb;color:{BLUE};font-size:22px">87 optimization runs</span>
    <span class="pill" style="background:#e8f0fb;color:{BLUE};font-size:22px">DeepSeek V4.1 Flash · Claude Haiku 5.5</span>
    <span class="pill" style="background:#e8f0fb;color:{BLUE};font-size:22px">NVIDIA RTX 6000 Ada</span>
  </div>
  <div style="font-size:28px;color:{INK};margin-top:80px">Ivan Grigorik · Thribhuvan Rapolu · Shreyas Chandgothia</div>
</div>
<div style="position:absolute;left:0;top:0;bottom:0;width:22px;background:{BLUE}"></div>"""
    return page(None, "", "", body).replace("<h1></h1>", "")


def box(x, y, w, h, title, lines, color, fill="#fff", title_size=26):
    t = "".join(f'<tspan x="{x + 22}" dy="30">{html.escape(l)}</tspan>' for l in lines)
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="{color}" stroke-width="2.5"/>'
            f'<rect x="{x}" y="{y}" width="10" height="{h}" rx="4" fill="{color}"/>'
            f'<text x="{x + 22}" y="{y + 40}" font-size="{title_size}" font-weight="700" fill="{INK}">{html.escape(title)}</text>'
            f'<text x="{x + 22}" y="{y + 50}" font-size="20" fill="{INK2}">{t}</text>')


def arrow(x1, y1, x2, y2, label="", color=INK2, lx=None, ly=None, dash=False, anchor="middle"):
    d = ' stroke-dasharray="8 6"' if dash else ""
    s = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2.5" marker-end="url(#a)"{d}/>'
    if label:
        s += (f'<text x="{lx if lx is not None else (x1 + x2) / 2}" y="{ly if ly is not None else (y1 + y2) / 2 - 10}" '
              f'font-size="19" fill="{color}" font-weight="600" text-anchor="{anchor}">{html.escape(label)}</text>')
    return s


def path_arrow(d, label="", color=INK2, lx=0, ly=0, dash=False, anchor="middle"):
    ds = ' stroke-dasharray="8 6"' if dash else ""
    s = f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5" marker-end="url(#a)"{ds}/>'
    if label:
        s += f'<text x="{lx}" y="{ly}" font-size="19" fill="{color}" font-weight="600" text-anchor="{anchor}">{html.escape(label)}</text>'
    return s


def slide_flowchart():
    W, H = 1728, 800
    s = [f'<svg width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg" font-family="Inter">',
         f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>']
    # Row 1: baseline -> Finder -> Finder output -> Fixer
    s.append(box(0, 20, 300, 190, "Baseline kernel", ["naive CUDA kernel.cuh", "+ immutable driver.cu"], MUTED))
    s.append(arrow(300, 115, 360, 115))
    s.append(box(360, 20, 410, 190, "① Finder agent", ["reads round table, profiles, SASS", "picks base round + strategies",
                                                       "from the 9-strategy catalog"], BLUE, fill="#f3f7fd"))
    s.append(arrow(770, 115, 830, 115))
    s.append(box(830, 20, 360, 190, "Finder output", ["base_round: kernel to edit", "strategies: catalog names,",
                                                      "e.g. uncoalesced access", "+ unvectorized loads"], BLUE))
    s.append(arrow(1190, 115, 1250, 115))
    s.append(box(1250, 20, 450, 190, "② Fixer agent", ["applies the strategies to the base", "round's kernel.cuh, returns",
                                                       "{kernel, summary}"], ORANGE, fill="#fdf4ef"))
    # Controller
    s.append(path_arrow("M1475,210 V290", "", INK2))
    s.append(f'<text x="1488" y="258" font-size="17" fill="{INK2}">kernel</text>')
    s.append(box(1080, 290, 620, 250, "③ Controller (Python, no LLM)",
                 ["1. build (nvcc)", "2. correctness cases vs CPU reference", "3. held-out seeds (seed + 100003)",
                  "4. compute-sanitizer (memcheck, racecheck, synccheck)"],
                 AQUA, fill="#f0faf6"))
    # Fail loop
    s.append(path_arrow("M1700,415 H1718 V115 H1702", "", RED, dash=True))
    s.append(f'<text x="1455" y="248" font-size="19" fill="{RED}" font-weight="700" text-anchor="end">✗ fail → repair (≤ 3×)</text>')
    s.append(f'<text x="1455" y="272" font-size="17" fill="{RED}" text-anchor="end">error text goes back to Fixer</text>')
    # Pass
    s.append(arrow(1080, 415, 900, 415, "✓ pass", AQUA, lx=990, ly=400))
    s.append(box(400, 330, 500, 170, "Save the record", ["paired timing vs round 0 (speedup)", "NCU profile for the next Finder",
                                                          "round_NN_<strategies>/"], VIOLET, fill="#f4f2fd"))
    s.append(path_arrow("M650,330 V270 H565 V215", "", INK2))
    s.append(f'<text x="668" y="300" font-size="19" fill="{INK2}" font-weight="600">next round (10 rounds)</text>')
    s.append(arrow(400, 415, 330, 415))
    s.append(box(0, 330, 330, 170, "Best kernel", ["fastest correct round", "vs PyTorch eager,", "torch.compile, cuBLAS"], GREEN,
                 fill="#f0f8f0"))
    # Variants band
    s.append(f'<rect x="0" y="590" width="{W}" height="190" rx="14" fill="{PANEL}"/>')
    s.append(f'<text x="30" y="640" font-size="26" font-weight="700" fill="{INK}">Methods compared</text>')
    variants = [("Two agents", "Finder → Fixer → Controller (above)", BLUE),
                ("Single agent + catalog", "one conversation, submit_kernel tool", ORANGE),
                ("Single agent, no catalog", "agent names its own strategies", AQUA),
                ("… no catalog, no profiling", "source + pass/fail + timings only", VIOLET)]
    for i, (name, desc, color) in enumerate(variants):
        x = 30 + i * 425
        s.append(f'<rect x="{x}" y="665" width="12" height="70" rx="4" fill="{color}"/>')
        s.append(f'<text x="{x + 26}" y="692" font-size="22" font-weight="700" fill="{INK}">{html.escape(name)}</text>')
        s.append(f'<text x="{x + 26}" y="725" font-size="19" fill="{INK2}">{html.escape(desc)}</text>')
    s.append("</svg>")
    return page(2, "The optimization loop", "Agents propose; only the controller's checks and timings decide.",
                f'<div style="margin-top:40px">{"".join(s)}</div>')


STRATEGIES = [
    ("Uncoalesced access", "sectors/request above ideal, bytes/sector < 100%",
     "make threadIdx.x walk the contiguous dimension; stage strided access through shared memory"),
    ("Bank conflicts", "shared-memory bank conflicts > 0, wavefronts/instr above ideal",
     "pad tiles ([32][33]) or XOR-swizzle the column index"),
    ("Unvectorized loads", "bytes per load instruction 64–128 B instead of 512 B",
     "16-byte loads: float4 / int4 / uint4, scalar tail"),
    ("Over-wide data types", "DRAM-bound and bytes ≈ elements × 4–8 B, FP64 math",
     "store FP16/BF16/FP8/int8, upcast in registers, FP32 accumulate"),
    ("Producer-consumer conflicts", "cp.async present but stall:barrier dominates",
     "deeper cp.async pipeline (S stages, wait_group(S−2))"),
    ("Missing reuse", "DRAM bytes ≫ unique footprint, low L1/L2 hit rate",
     "shared-memory tiling, register blocking, L2-friendly block order"),
    ("Exposed load latency", "stall:long_scoreboard top, DRAM & SM < 60%, eligible warps < 1",
     "cp.async multi-stage prefetch, more loads in flight, occupancy"),
    ("Unfused kernels", "back-to-back kernels round-trip an intermediate through DRAM",
     "fuse the elementwise epilogue into the producer's registers"),
    ("Global atomics / cross-block", "many global atomics/reductions, stall:membar",
     "warp shuffle → shared → one atomic per block; privatized bins"),
]


def slide_strategies():
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED, BLUE]
    cards = []
    for i, (name, sig, fix) in enumerate(STRATEGIES):
        cards.append(f"""<div class="card" style="border-left:8px solid {colors[i]};padding:20px 24px">
  <div style="font-size:26px;font-weight:700">{i + 1}. {html.escape(name)}</div>
  <div style="font-size:19px;color:{INK2};margin-top:12px"><b style="color:{INK}">Signature</b> · {html.escape(sig)}</div>
  <div style="font-size:19px;color:{INK2};margin-top:8px"><b style="color:{INK}">Fix</b> · {html.escape(fix)}</div>
</div>""")
    body = f"""<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin-top:40px">{''.join(cards)}</div>
<div style="font-size:20px;color:{INK2};margin-top:24px">Each catalog entry pairs a <b>profiling signature</b> (Nsight Compute
metrics the Finder looks for) with a <b>fix</b> and sm_89 limits (shared memory, L2, cp.async), in <span class="mono">memory_optimization_strategy.json</span>.</div>"""
    return page(3, "The memory-optimization strategy catalog", "Nine strategies, each a profile pattern plus a fix", body)


def slide_profile():
    run = sorted(glob.glob(str(ROOT / "runs/*memory_suite2_spmv_single_agent_no_catalog_haiku_10rounds")))[-1]
    def prof(rnd):
        p = json.loads(next(Path(run, "rounds").glob(f"round_{rnd:02d}*")).joinpath("profile/summary.json").read_text())
        m = {x["name"]: x["value"] for x in p["metrics"]}
        m.update({x["name"]: x["value"] for x in p["derived"]})
        m.update(p.get("launch", {}))
        return m
    a, b = prof(0), prof(1)
    rows = [("Kernel time", "gpu__time_duration.sum", lambda v: f"{v / 1e6:.2f} ms"),
            ("DRAM throughput", "dram__throughput.avg.pct_of_peak_sustained_elapsed", lambda v: f"{v:.1f}% of peak"),
            ("Achieved DRAM bandwidth", "achieved_dram_bandwidth", lambda v: f"{v:.0f} GB/s"),
            ("Useful bytes per sector (loads)", "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct", lambda v: f"{v:.1f}%"),
            ("Global load requests", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", lambda v: f"{v / 1e6:.1f} M"),
            ("Stall: long scoreboard", "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct", lambda v: f"{v:.1f}%"),
            ("Stall: barrier", "smsp__warp_issue_stalled_barrier_per_warp_active.pct", lambda v: f"{v:.1f}%"),
            ("Shared-memory bank conflicts", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", lambda v: f"{v / 1e6:.1f} M" if v else "0"),
            ("Warps active (occupancy)", "sm__warps_active.avg.pct_of_peak_sustained_active", lambda v: f"{v:.1f}%")]
    trs = "".join(f'<tr><td>{n}</td><td class="num">{f(a[k])}</td><td class="num"><b>{f(b[k])}</b></td></tr>' for n, k, f in rows)
    snippet = """{ "round": 0, "kernel": "spmv_kernel",
  "case": "canonical_16M_rows_powerlaw",
  "metrics": [
    {"name": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
     "value": 24.09, "unit": "%"},
    {"name": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
     "value": 64.22, "unit": "%"},
    ... 37 Nsight Compute metrics ...
  ],
  "derived": [
    {"name": "global_load_sectors_per_request", "value": 2.074,
     "formula": "l1tex__t_sectors_..._ld.sum / l1tex__t_requests_..._ld.sum"},
    {"name": "achieved_dram_bandwidth", "value": 219.5, "unit": "GB/s"}, ...
  ],
  "launch": { "grid_size": 65536, "block_size": 256,
              "registers_per_thread": 40, "waves_per_multiprocessor": 76.9,
              "occupancy_limit_registers": 6, ... },
  "missing": [] }"""
    body = f"""<div style="display:grid;grid-template-columns:840px 1fr;gap:40px;margin-top:40px">
  <div>
    <div style="font-size:24px;font-weight:700;margin-bottom:14px">What the agent receives (JSON, per correct round)</div>
    <div class="card" style="background:#1d1d1b;border:none;padding:24px"><pre style="font-size:16.5px;line-height:1.5;color:#e8e6df">{html.escape(snippet)}</pre></div>
    <div style="font-size:19px;color:{INK2};margin-top:16px">Collected with <span class="mono">ncu</span> on the timed shape; the
      Finder can also read SASS and any earlier round's profile.</div>
  </div>
  <div>
    <div style="font-size:24px;font-weight:700;margin-bottom:14px">Example: SpMV (Sparse Matrix–Vector multiplication), baseline → the agent's first kernel</div>
    <table style="width:100%;font-size:21px"><tr><th>Metric</th><th class="num">Round 0</th><th class="num">Round 1</th></tr>{trs}</table>
    <div class="card" style="margin-top:22px;background:{PANEL};border:none;font-size:20px;line-height:1.45">
      <b>Reading it:</b> round 1 fixed the memory-latency problem (long-scoreboard stalls 64% → 11%, DRAM 24% → 51%)
      but introduced barrier stalls and bank conflicts, which points at the next round's strategy.</div>
  </div>
</div>"""
    return page(4, "Profiling summary", "Nsight Compute metrics, derived ratios and launch limits, as JSON", body)


GEMM_SHAPES = [("square_16k", "16384 × 16384 × 16384", "compute-heavy"),
               ("mlp_prefill", "8192 × 28672 × 8192", "LLM MLP prefill"),
               ("decode_m32", "32 × 28672 × 8192", "weight-traffic bound"),
               ("splitk_k256k", "1024 × 1024 × 262144", "very long reduction"),
               ("wide_k256", "32768 × 32768 × 256", "4 GiB output, short K")]


def gemm_chart(comp, cats, methods, models, width, height):
    """6 bars per shape (3 methods x 2 models): method = hue, Haiku = hatched. Baseline and cuBLAS as reference ticks."""
    colors = {"two_agent": BLUE, "single": ORANGE, "single_nocat": AQUA}
    left, right, top, bottom = 80, 20, 30, 104
    plot_w, plot_h = width - left - right, height - top - bottom
    ymax = 150
    y = lambda v: top + plot_h * (1 - v / ymax)
    out = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" font-family="Inter"><defs>']
    for m, c in colors.items():
        out.append(f'<pattern id="h_{m}" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                   f'<rect width="10" height="10" fill="{c}" opacity="0.35"/><rect width="5" height="10" fill="{c}"/></pattern>')
    out.append("</defs>")
    for t in range(0, ymax + 1, 30):
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{LINE}"/>')
        out.append(f'<text x="{left - 12}" y="{y(t) + 6:.1f}" font-size="18" fill="{MUTED}" text-anchor="end">{t}</text>')
    out.append(f'<text transform="translate(18,{top + plot_h / 2}) rotate(-90)" font-size="18" fill="{INK2}" '
               f'text-anchor="middle">TFLOPS (higher is better)</text>')
    group_w = plot_w / len(cats)
    bar_w, gap, model_gap = 40, 3, 16
    span = 6 * bar_w + 4 * gap + model_gap
    base = y(0)
    for ci, cat in enumerate(cats):
        gx = left + group_w * ci + (group_w - span) / 2
        ref = comp[(cat, models[0], "two_agent")]
        x = gx
        for mi, model in enumerate(models):
            for m, _ in methods:
                v = comp[(cat, model, m)]["best_tflops"]
                fill = colors[m] if mi == 0 else f"url(#h_{m})"
                yt = y(v)
                out.append(f'<path d="M{x:.1f},{base:.1f} V{yt + 4:.1f} Q{x:.1f},{yt:.1f} {x + 4:.1f},{yt:.1f} '
                           f'H{x + bar_w - 4:.1f} Q{x + bar_w:.1f},{yt:.1f} {x + bar_w:.1f},{yt + 4:.1f} V{base:.1f} Z" '
                           f'fill="{fill}" stroke="{SURFACE}" stroke-width="1"/>')
                out.append(f'<text x="{x + bar_w / 2:.1f}" y="{yt - 8:.1f}" font-size="15" font-weight="600" fill="{INK}" '
                           f'text-anchor="middle">{v:.0f}</text>')
                x += bar_w + gap
            x += model_gap - gap
        for value, color, dash in ((ref["cublas_tflops"], INK, ""), (ref["baseline_tflops"], INK, ' stroke-dasharray="7 4"')):
            out.append(f'<line x1="{gx - 10:.1f}" x2="{gx + span + 10:.1f}" y1="{y(value):.1f}" y2="{y(value):.1f}" '
                       f'stroke="#ffffff" stroke-width="5"/>')
            out.append(f'<line x1="{gx - 10:.1f}" x2="{gx + span + 10:.1f}" y1="{y(value):.1f}" y2="{y(value):.1f}" '
                       f'stroke="{color}" stroke-width="2.5"{dash}/>')
        out.append(f'<text x="{gx + span + 14:.1f}" y="{y(ref["baseline_tflops"]) + 5:.1f}" font-size="14" fill="{INK}">'
                   f'{ref["baseline_tflops"]:.0f}</text>')
        # cuBLAS / baseline value labels at the group's right end
        out.append(f'<text x="{gx + span + 14:.1f}" y="{y(ref["cublas_tflops"]) + 5:.1f}" font-size="14" fill="{INK}">'
                   f'{ref["cublas_tflops"]:.0f}</text>')
        mid = left + group_w * (ci + 0.5)
        out.append(f'<text x="{mid:.1f}" y="{base + 32:.1f}" font-size="21" fill="{INK}" text-anchor="middle" '
                   f'class="mono">{cat}</text>')
        mnk = next(d for n, d, _ in GEMM_SHAPES if n == cat).replace(" ", "")
        out.append(f'<text x="{mid:.1f}" y="{base + 58:.1f}" font-size="16" fill="{INK2}" text-anchor="middle">{mnk}</text>')
        m_, n_, k_ = (int(v) for v in mnk.split("×"))
        flops, nbytes = 2 * m_ * n_ * k_, 2 * m_ * k_ + 2 * k_ * n_ + 4 * m_ * n_
        t_compute, t_memory = flops / 364e12, nbytes / 960e9
        limit = flops / max(t_compute, t_memory) / 1e12
        kind = "compute-bound" if t_compute >= t_memory else "memory-bound"
        out.append(f'<text x="{mid:.1f}" y="{base + 84:.1f}" font-size="17" font-weight="600" fill="{INK}" '
                   f'text-anchor="middle">limit: {limit:.0f} TFLOPS ({kind})</text>')
        out.append(f'<text x="{gx + span / 4:.1f}" y="{base - 8:.1f}" font-size="0" fill="none"></text>')
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{base:.1f}" y2="{base:.1f}" stroke="{INK2}" stroke-width="1.5"/>')
    out.append("</svg>")
    return "".join(out)


def slide_gemm():
    runs = latest_runs("*_gemm_*_10rounds")
    comp = {}
    for (bench, model, method), (run, state) in runs.items():
        c = run / "best/gemm_comparison.json"
        if c.exists():
            comp[(bench.removeprefix("gemm_"), model, method)] = json.loads(c.read_text())
    methods = [("two_agent", "Two agents"), ("single", "Single + catalog"), ("single_nocat", "Single, no catalog")]
    models = ["DeepSeek V4.1", "Haiku 5.5"]
    cats = [s for s, _, _ in GEMM_SHAPES]
    chart = gemm_chart(comp, cats, methods, models, 1728, 650)
    swatch = lambda fill: (f'<span style="width:22px;height:22px;border-radius:4px;display:inline-block;{fill}"></span>')
    hatch = lambda c: f"background:repeating-linear-gradient(45deg,{c} 0 5px,{c}59 5px 10px)"
    items = [(swatch(f"background:{c}"), n) for c, n in ((BLUE, "Two agents"), (ORANGE, "Single + catalog"),
                                                          (AQUA, "Single, no catalog"))]
    items += [(swatch(f"background:{MUTED}"), "DeepSeek V4.1 (solid)"), (swatch(hatch(MUTED)), "Haiku 5.5 (hatched)"),
              (f'<span style="width:30px;border-top:3px solid {INK};display:inline-block"></span>', "cuBLAS"),
              (f'<span style="width:30px;border-top:3px dashed {INK2};display:inline-block"></span>', "naive baseline")]
    leg = '<div style="display:flex;gap:26px;font-size:20px;color:%s;align-items:center;flex-wrap:wrap">' % INK2 + "".join(
        f'<span style="display:flex;align-items:center;gap:9px">{sw}{html.escape(n)}</span>' for sw, n in items) + "</div>"
    body = f"""<div style="margin-top:30px">{leg}<div style="margin-top:18px">{chart}</div>
<div style="font-size:19px;color:{INK2};margin-top:6px;line-height:1.45">Best round of each run, TFLOPS from 30-sample medians.
FP16 × FP16 → FP32, shape fixed at compile time; cuBLAS = <span class="mono">torch.mm(..., out_dtype=float32)</span>.
One run per bar. Limit = roofline: max(FLOPs / 364 TFLOPS FP16 tensor peak, minimum bytes / 960 GB/s).</div></div>"""
    return page(5, "Shape-specific GEMM kernels", "Agents beat cuBLAS on 4 of 5 shapes; up to 9.5× over the baseline", body)


def slide_gemm_table():
    runs = latest_runs("*_gemm_*_10rounds")
    comp = {}
    for (bench, model, method), (run, state) in runs.items():
        c = run / "best/gemm_comparison.json"
        if c.exists():
            comp[(bench.removeprefix("gemm_"), model, method)] = json.loads(c.read_text())
    methods = [("two_agent", "Two agents"), ("single", "Single + catalog"), ("single_nocat", "Single, no catalog")]
    models = ["DeepSeek V4.1", "Haiku 5.5"]
    head = "".join(f"<th class='num'>{n}</th>" for _, n in methods)
    trs = ""
    for shape, mnk, regime in GEMM_SHAPES:
        for mi, model in enumerate(models):
            cells = ""
            for m, _ in methods:
                c = comp.get((shape, model, m))
                if not c:
                    cells += "<td class='num'>–</td>"
                    continue
                v = c["speedup_vs_cublas"]
                color = GREEN if v >= 1.02 else (RED if v < 0.98 else INK)
                cells += f"<td class='num' style='color:{color};font-weight:700'>{v:.2f}×</td>"
            lead = (f"<td rowspan=2 class='mono' style='font-size:22px'>{shape}</td>"
                    f"<td rowspan=2 class='mono' style='font-size:19px;color:{INK2}'>{mnk}</td>") if mi == 0 else ""
            trs += f"<tr>{lead}<td>{model}</td>{cells}</tr>"
    body = f"""<table style="width:100%;font-size:23px;margin-top:40px">
<tr><th>Shape</th><th>M × N × K</th><th>Model</th>{head}</tr>{trs}</table>
<div style="font-size:20px;color:{INK2};margin-top:22px;line-height:1.45">Best round of each run vs cuBLAS
(<span class="mono">torch.mm(..., out_dtype=float32)</span>), 30-sample medians, one run per cell.
<b style="color:{GREEN}">Green</b> = faster than cuBLAS, <b style="color:{RED}">red</b> = slower, black = within 2%.</div>"""
    return page(6, "GEMM: speedup vs cuBLAS, every run", "23 of 30 runs beat cuBLAS; the other 7 tie it (within 2%)", body)


KERNELS = [
    ("spmv", "Sparse matrix × vector (CSR)", "16M × 16M, ~136M nonzeros, power-law row lengths",
     "one thread per row", "irregular gathers of x, load imbalance on long rows", "cuSPARSE (torch CSR)"),
    ("paged_attention", "Decode attention over a paged KV cache", "batch 64, 32 / 8 heads, dim 128, 16-token pages, lengths 1–16k",
     "one block per (head, seq), re-reads KV per query head", "KV streamed once per token; GQA reuse; indirection", "gather + bmm + softmax"),
    ("scan", "Inclusive prefix sum (uint32)", "2^28 values (1 GiB in, 1 GiB out)",
     "textbook Blelloch, 3 passes", "ideal is 1 read + 1 write: single-pass decoupled look-back", "torch.cumsum (CUB)"),
    ("scatter_add", "Embedding-backward scatter-add", "4M × 128 floats into 1M rows, Zipf(1.1) duplicate indices",
     "one float atomicAdd per element", "atomic contention on hot rows, 2 GiB of gradients", "index_add_"),
    ("w4a16_gemv", "4-bit weight GEMV (LLM decode)", "m=4, n=57344, k=16384, int4 weights, group-128 scales",
     "one thread per output, uncoalesced weights", "448 MiB of packed weights read once; dequant in registers", "unpack + torch.mm"),
]


SIMPLE_KERNELS = [
    ("spmv", "Sparse matrix × vector",
     "Multiplies a huge table that is mostly zeros by a list of numbers, storing only the non-zeros.",
     "Graph analytics, scientific simulation",
     "Jumps around memory to fetch values, and does almost no math per value."),
    ("paged_attention", "Attention for LLM text generation",
     "For each new word, the model looks back at every earlier word, stored in small memory pages.",
     "Chatbots and LLM serving",
     "Has to re-read the whole conversation history for every new word."),
    ("scan", "Running total",
     "Each output is the sum of all inputs before it: [3, 1, 4] → [3, 4, 8].",
     "Sorting, filtering, stream compaction",
     "Only one addition per number, so speed is how fast data can be read and written."),
    ("scatter_add", "Adding into shared slots",
     "Millions of updates are added into a table; popular rows receive many updates.",
     "Training embeddings (recommenders, LLMs)",
     "Updates to the same row collide, and a lot of data is moved."),
    ("w4a16_gemv", "Compressed matrix × vector",
     "Multiplies by a weight matrix stored as 4-bit numbers (4× smaller than normal).",
     "Running compressed LLMs, one word at a time",
     "Reading the weights from memory is almost the whole job."),
]


def slide_kernels():
    colors = [BLUE, ORANGE, AQUA, YELLOW, VIOLET]
    cards = ""
    for (name, title, what, used, why), c in zip(SIMPLE_KERNELS, colors):
        cards += f"""<div class="card" style="border-top:8px solid {c};padding:26px 26px;display:flex;flex-direction:column;gap:20px">
  <div class="mono" style="font-size:27px;font-weight:700">{name}</div>
  <div style="font-size:21px;line-height:1.4">{html.escape(what)}</div>
  <div style="font-size:20px;color:{INK2};line-height:1.4"><b style="color:{INK}">Used in</b><br>{html.escape(used)}</div>
  <div style="font-size:20px;color:{INK2};line-height:1.4"><b style="color:{INK}">Why it's slow</b><br>{html.escape(why)}</div>
</div>"""
    body = f"""<div style="display:grid;grid-template-columns:repeat(5,1fr);gap:20px;margin-top:40px">{cards}</div>
<div class="card" style="margin-top:28px;background:{PANEL};border:none;font-size:22px;line-height:1.5">
  Each kernel starts from a simple, unoptimized CUDA version. Every result the agents produce is checked against
  a CPU reference on several input sizes before it counts.</div>"""
    return page(7, "Five memory-bound kernels", "Real LLM / sparse workloads where DRAM traffic, not math, sets the time", body)


def slide_memory_results():
    runs = latest_runs("*_memory_suite2_*_10rounds")
    methods = [("two_agent", "Two agents"), ("single", "Single + catalog"), ("single_nocat", "Single, no catalog"),
               ("single_nocat_noprof", "No catalog, no profiling")]
    models = ["DeepSeek V4.1", "Haiku 5.5"]
    names = [k[0] for k in KERNELS]
    best_base, best_compile = [], []
    data = {}
    for name in names:
        bb = bc = 0
        for model in models:
            for m, _ in methods:
                run, state = runs[(f"memory_{name}", model, m)]
                c = json.loads((run / "best/torch_comparison.json").read_text())
                data[(name, model, m)] = (loop_speedup(state), c["speedup_vs_torch_compile"])
                bb, bc = max(bb, loop_speedup(state)), max(bc, c["speedup_vs_torch_compile"])
        best_base.append(bb)
        best_compile.append(bc)
    chart = bar_chart(names, [("vs naive CUDA baseline", BLUE, best_base), ("vs torch.compile", ORANGE, best_compile)],
                      820, 600, log=True, ymax=40, ref_line=(1, ""), ylabel="best speedup (log scale)")
    head = "".join(f"<th class='num' style='font-size:16px;line-height:1.2'>{n}</th>" for _, n in methods)
    trs = ""
    for name in names:
        for mi, model in enumerate(models):
            cells = ""
            for m, _ in methods:
                base, comp = data[(name, model, m)]
                color = GREEN if comp >= 1.02 else (RED if comp < 0.98 else INK)
                cells += (f"<td class='num' style='font-size:18px'><b>{base:.2f}×</b> "
                          f"<span style='color:{color};font-size:16px'>({comp:.2f}×)</span></td>")
            label = f"<td rowspan=2 class='mono' style='font-size:18px'>{name}</td>" if mi == 0 else ""
            trs += f"<tr>{label}<td style='font-size:16px;color:{INK2}'>{model.split()[0]}</td>{cells}</tr>"
    body = f"""<div style="display:grid;grid-template-columns:820px 1fr;gap:40px;margin-top:30px">
  <div>{legend([("vs naive CUDA baseline", BLUE), ("vs torch.compile", ORANGE)])}<div style="margin-top:10px">{chart}</div>
    <div style="font-size:18px;color:{INK2}">Best of the 8 runs per kernel. Dashed line = parity (1×).</div></div>
  <div>
    <div style="font-size:22px;font-weight:700;margin-bottom:8px">Every run: speedup vs baseline <span style="font-weight:400;color:{INK2}">(vs torch.compile)</span></div>
    <table style="width:100%"><tr><th style="font-size:16px">Kernel</th><th></th>{head}</tr>{trs}</table>
    <div style="font-size:18px;color:{INK2};margin-top:14px;line-height:1.45">399 / 400 rounds correct. Four kernels end near the
      DRAM limit (paged attention ~100%, GEMV 93%, scan 87%, scatter-add ~80%); methods differ by only ~5–8%.</div>
  </div>
</div>"""
    return page(8, "Memory-bound kernels: results", "Up to 19× over the naive kernels, 9× over torch.compile", body)


def slide_example():
    run = sorted(glob.glob(str(ROOT / "runs/*memory_suite2_w4a16_gemv_two_agent_haiku_10rounds")))[-1]
    rounds = sorted(Path(run, "rounds").glob("round_*"))
    speed = []
    for d in rounds:
        p = json.loads((d / "results.json").read_text())["performance"]
        speed.append(p["speedup_vs_baseline"] if p else 1.0)
    def prof(d):
        p = json.loads((d / "profile/summary.json").read_text())
        m = {x["name"]: x["value"] for x in p["metrics"]}
        m.update({x["name"]: x["value"] for x in p["derived"]})
        return m
    p0, p1 = prof(rounds[0]), prof(rounds[1])
    baseline = """// one thread per output y[row][col]
const int col = blockIdx.x * blockDim.x + threadIdx.x;
const unsigned* w = qweight + col * (k / 8);  // stride k/2 B
for (int word = 0; word < k / 8; ++word) {
  unsigned packed = w[word];        // 4-B uncoalesced load
  float scale = half2float(s[word * 8 / 128]);
  for (int j = 0; j < 8; ++j)
    sum += x[row][word*8 + j] *
           (((packed >> 4*j) & 15) - 8) * scale;
}"""
    opt = """// warp = 4 columns; lane owns one 32-weight chunk per k-tile
uint4 wv = wrow[c][(k0 >> 5) + lane];  // 16-B coalesced load
// x tile (4 rows × 1024 k) staged once in XOR-swizzled smem,
// reused by 8 warps × 4 columns
xs[r][u ^ ((u >> 2) & 7)] = xv[i];
// exact nibble → float with a magic-number trick
float wq = __uint_as_float(0x4B000000u | nib) - 8388616.0f;
part[c][r] = fmaf(xf[i], wq, part[c][r]);
acc[c][r] = fmaf(scale, part[c][r], acc[c][r]); // scale once/chunk
v += __shfl_xor_sync(0xffffffff, v, off);       // warp reduce"""
    bars = bar_chart([str(i) for i in range(len(speed))], [("speedup", BLUE, speed)], 760, 300, ymax=20, fmt="{:.1f}",
                     ylabel="× vs round 0")
    metrics = [("Kernel time (ncu)", f"{p0['gpu__time_duration.sum'] / 1e6:.2f} ms", f"{p1['gpu__time_duration.sum'] / 1e6:.2f} ms"),
               ("DRAM throughput", f"{p0['dram__throughput.avg.pct_of_peak_sustained_elapsed']:.0f}%", f"{p1['dram__throughput.avg.pct_of_peak_sustained_elapsed']:.0f}%"),
               ("Useful bytes / sector", f"{p0['smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct']:.0f}%", f"{p1['smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct']:.0f}%"),
               ("DRAM bytes read", f"{p0['dram__bytes_read.sum'] / 2**20:.0f} MiB", f"{p1['dram__bytes_read.sum'] / 2**20:.0f} MiB")]
    mt = "".join(f"<tr><td>{n}</td><td class='num'>{a}</td><td class='num'><b>{b}</b></td></tr>" for n, a, b in metrics)
    body = f"""<div style="display:grid;grid-template-columns:1fr 1fr;gap:36px;margin-top:28px">
  <div>
    <div style="font-size:22px;font-weight:700;margin-bottom:10px"><span class="pill" style="background:{PANEL};color:{INK2}">Round 0</span> baseline (naive)</div>
    <div class="card" style="background:#1d1d1b;border:none;padding:20px"><pre style="font-size:17px;line-height:1.5;color:#e8e6df">{html.escape(baseline)}</pre></div>
    <div style="font-size:22px;font-weight:700;margin:22px 0 10px"><span class="pill" style="background:#e8f0fb;color:{BLUE}">Round 1</span> Fixer's kernel (excerpt): {speed[1]:.1f}×</div>
    <div class="card" style="background:#1d1d1b;border:none;padding:20px"><pre style="font-size:17px;line-height:1.5;color:#e8e6df">{html.escape(opt)}</pre></div>
  </div>
  <div>
    <div style="font-size:21px;color:{INK2};line-height:1.45"><b style="color:{INK}">Finder's pick for round 1:</b>
      uncoalesced access + unvectorized loads + missing reuse. <b style="color:{INK}">Haiku 5.5, two-agent method.</b></div>
    <table style="width:100%;font-size:21px;margin-top:16px"><tr><th>Profile</th><th class="num">Round 0</th><th class="num">Round 1</th></tr>{mt}</table>
    <div style="font-size:21px;font-weight:700;margin:24px 0 4px">Speedup by round (best: round 9, {max(speed):.2f}×)</div>
    {bars}
    <div style="font-size:18px;color:{INK2}">Rounds 2–10 add cp.async pipelining and deeper prefetch: +7% on top of round 1.</div>
  </div>
</div>"""
    return page(9, "Example: optimizing the W4A16 GEMV", "m=4, n=57344, k=16384 · 448 MiB of int4 weights · RTX 6000 Ada (960 GB/s)", body)


def slide_todo():
    items = [("RLM agent with the complete profile", BLUE,
              ["Today the agent sees a ~40-metric JSON summary.",
               "Give a Recursive Language Model agent the full Nsight Compute report (every section, source-level "
               "counters, SASS) and let it query it programmatically instead of truncating.",
               "Ablation so far: removing the profile summary changes the result by ≤ 4% for 8 of 10 kernel/model pairs."]),
             ("Harder memory-bound kernels", ORANGE,
              ["Four of five kernels already end at 80–100% of DRAM bandwidth, so there is little headroom left.",
               "Find kernels with more room: irregular / multi-stage workloads, fused pipelines, larger working sets "
               "than the 96 MB L2.",
               "Compare against libraries: cuSPARSE, CUB, FlashInfer."]),
             ("Formal verification", AQUA,
              ["Correctness today is testing: CPU references, odd shapes, held-out seeds, compute-sanitizer.",
               "Add formal checks of the generated kernels (memory safety, race freedom, equivalence with the "
               "baseline) so every accepted round is proven, not only tested."])]
    cards = ""
    for i, (title, color, lines) in enumerate(items):
        li = "".join(f"<li style='margin-bottom:14px'>{html.escape(l)}</li>" for l in lines)
        cards += f"""<div class="card" style="border-top:10px solid {color};padding:32px 34px">
  <div style="font-size:22px;color:{color};font-weight:700">{i + 1:02d}</div>
  <div style="font-size:32px;font-weight:700;margin:8px 0 22px">{html.escape(title)}</div>
  <ul style="font-size:22px;color:{INK2};line-height:1.45;padding-left:24px">{li}</ul></div>"""
    body = f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:28px;margin-top:48px">{cards}</div>'
    return page(10, "Next steps", "", body)


SLIDES = [("01_title", slide_title), ("02_flowchart", slide_flowchart), ("03_strategies", slide_strategies),
          ("04_profiling_summary", slide_profile), ("05_gemm_shapes", slide_gemm), ("06_gemm_vs_cublas", slide_gemm_table),
          ("07_memory_kernels", slide_kernels), ("08_memory_results", slide_memory_results),
          ("09_example_kernel", slide_example), ("10_next_steps", slide_todo)]


def main():
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, make in SLIDES:
            page_path = Path(tmp) / f"{name}.html"
            page_path.write_text(make(), encoding="utf-8")
            (OUT / "html").mkdir(exist_ok=True)
            (OUT / "html" / f"{name}.html").write_text(page_path.read_text(encoding="utf-8"), encoding="utf-8")
            subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                            "--force-device-scale-factor=1", "--window-size=1920,1080",
                            f"--screenshot={OUT / (name + '.png')}", page_path.as_uri()],
                           check=True, capture_output=True, timeout=60)
            print(OUT / f"{name}.png")


if __name__ == "__main__":
    main()
