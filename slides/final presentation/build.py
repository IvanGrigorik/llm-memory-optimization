"""Build the slide images (1920x1080 PNG) in this folder.

Usage: python3 build.py   (needs google-chrome for rendering)
Numbers come from the run folders under runs/ and from the mid-presentation chart.
"""
import math
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML = HERE / "html"

INK, MUTED, BODY, GRID = "#111827", "#6b7280", "#1f2937", "#e5e7eb"
BLUE, ORANGE, GREEN, PURPLE, RED = "#2563eb", "#ea580c", "#16a34a", "#7c3aed", "#dc2626"
BLUE_BG, ORANGE_BG, GREEN_BG, PURPLE_BG, GRAY_BG = "#dbeafe", "#ffedd5", "#dcfce7", "#ede9fe", "#f3f4f6"
LIGHT_BLUE, GRAY = "#7da7f2", "#6b7280"

CSS = f"""
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: 1920px; height: 1080px; overflow: hidden; }}
body {{ background: #ffffff; color: {BODY}; font-family: Arial, 'Liberation Sans', Helvetica, sans-serif; position: relative; }}
h1 {{ position: absolute; left: 96px; top: 52px; right: 96px; font-size: 62px; font-weight: 700; color: {INK}; letter-spacing: -0.5px; white-space: nowrap; }}
.sub {{ position: absolute; left: 96px; top: 130px; right: 96px; font-size: 31px; color: {MUTED}; white-space: nowrap; }}
.who {{ position: absolute; right: 96px; top: 70px; background: {ORANGE_BG}; color: {ORANGE}; font-weight: 700; font-size: 23px; padding: 14px 28px; border-radius: 999px; }}
.foot {{ position: absolute; left: 96px; bottom: 44px; font-size: 23px; color: {MUTED}; }}
.abs {{ position: absolute; }}
.card {{ position: absolute; border-radius: 16px; padding: 26px 30px; }}
.card h2 {{ font-size: 31px; font-weight: 700; color: {INK}; margin-bottom: 10px; }}
.card p {{ font-size: 25px; line-height: 1.36; }}
.chip {{ display: inline-block; background: {GRAY_BG}; border-radius: 999px; padding: 10px 22px; font-size: 24px; font-weight: 700; color: {BODY}; margin-right: 12px; white-space: nowrap; }}
.mono {{ font-family: 'DejaVu Sans Mono', monospace; }}
table {{ border-collapse: collapse; width: 100%; }}
th {{ background: {INK}; color: #fff; text-align: left; font-size: 25px; padding: 16px 20px; }}
td {{ font-size: 25px; padding: 17px 20px; border: 1px solid #d1d5db; line-height: 1.3; vertical-align: top; }}
"""


def page(title, sub, body):
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"
            f"<h1>{title}</h1><div class='sub'>{sub}</div>{body}"
            "<div class='foot'>memopt · LLM agents for memory-aware CUDA kernel optimization</div></body></html>")


def card(x, y, w, h, bg, inner, extra=""):
    return f"<div class='card' style='left:{x}px;top:{y}px;width:{w}px;height:{h}px;background:{bg};{extra}'>{inner}</div>"


def arrow(points, color=INK, dash=""):
    d = "M " + " L ".join(f"{x} {y}" for x, y in points)
    marker = {INK: "ai", RED: "ar", GREEN: "ag"}[color]
    return f"<path d='{d}' fill='none' stroke='{color}' stroke-width='3' {dash} marker-end='url(#{marker})'/>"


DEFS = "<defs>" + "".join(
    f"<marker id='{i}' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='8' markerHeight='8' orient='auto-start-reverse'>"
    f"<path d='M0 0 L10 5 L0 10 z' fill='{c}'/></marker>" for i, c in (("ai", INK), ("ar", RED), ("ag", GREEN))) + "</defs>"


def overlay(inner):
    return f"<svg class='abs' style='left:0;top:0' width='1920' height='1080' font-family='Arial, Liberation Sans, sans-serif'>{DEFS}{inner}</svg>"


# ---------------------------------------------------------------- slide 1
def slide1():
    top, h = 440, 200
    b = card(396, 262, 290, 104, BLUE_BG, f"<h2 style='color:{BLUE};font-size:27px;margin-bottom:4px'>Profile summary</h2><p>37 Nsight metrics</p>", "padding:18px 24px")
    b += card(706, 262, 290, 104, BLUE_BG, f"<h2 style='color:{BLUE};font-size:27px;margin-bottom:4px'>Strategy catalog</h2><p>9 memory strategies</p>", "padding:18px 24px")
    b += card(96, top, 290, h, GRAY_BG, "<h2>Kernel</h2><p>naive or expert<br>CUDA source</p>")
    b += card(486, top, 400, h, BLUE_BG, f"<h2 style='color:{BLUE}'>① Finder</h2><p>picks the round to build on<br>and the strategies to apply</p>")
    b += card(986, top, 370, h, ORANGE_BG, f"<h2 style='color:{ORANGE}'>② Fixer</h2><p>rewrites the kernel<br>for those strategies</p>")
    b += card(1456, top, 368, h, GREEN_BG, f"<h2 style='color:{GREEN}'>③ Controller</h2><p>Python, no LLM:<br>builds, checks, times</p>")
    b += (f"<div class='abs' style='left:712px;top:656px;font-size:24px;color:{MUTED};font-style:italic'>"
          "new Finder and new Fixer every round</div>")
    b += f"<div class='abs' style='left:1160px;top:656px;width:456px;text-align:right;font-size:24px;color:{RED};font-style:italic'>fail → back to Fixer (≤ 3 repairs)</div>"
    b += (f"<div class='abs' style='left:486px;top:742px;width:1338px;text-align:center;font-size:25px;color:{GREEN};font-weight:700'>"
          "pass → kernel, diff, profile and timing recorded → next round</div>")
    s = arrow([(386, 540), (482, 540)]) + arrow([(886, 540), (982, 540)]) + arrow([(1356, 520), (1452, 520)])
    s += arrow([(1456, 572), (1360, 572)], RED)
    s += arrow([(541, 366), (600, 436)]) + arrow([(851, 366), (790, 436)])
    s += arrow([(1640, 640), (1640, 728), (686, 728), (686, 644)], GREEN)
    return page("Version 1: Finder → Fixer → Controller", "", b + overlay(s))


# ---------------------------------------------------------------- slide 2
CATALOG = [
    ("Move fewer bytes", BLUE, BLUE_BG, [
        ("Over-wide data types", "DRAM-bound; bytes read = elements × 4 or 8 B", "store FP16 / FP8 / int8, widen in registers"),
        ("Missing reuse", "DRAM bytes read ≫ input footprint", "tile in shared memory, block in registers"),
        ("Unfused kernels", "a second kernel only re-reads the first's output", "fuse the elementwise step before the store")]),
    ("Move bytes efficiently", ORANGE, ORANGE_BG, [
        ("Uncoalesced access", "sectors per request above the ideal", "reorder indexing, or stage through shared memory"),
        ("Unvectorized loads", "under 512 B per load instruction", "16-byte loads (float4 / uint4) per thread"),
        ("Bank conflicts", "shared-memory bank conflicts > 0", "pad or swizzle the shared-memory tile")]),
    ("Don't wait on memory", GREEN, GREEN_BG, [
        ("Exposed load latency", "long-scoreboard is the top stall; DRAM not saturated", "cp.async pipeline, more loads in flight"),
        ("Producer–consumer conflicts", "cp.async present, but barrier stalls dominate", "deeper pipeline, loads overlap compute"),
        ("Global atomics", "many global atomics, or membar stalls", "reduce in warp → shared memory → one atomic per block")]),
]


def slide2():
    b = ""
    w, gap = 552, 36
    for i, (group, color, bg, items) in enumerate(CATALOG):
        x = 96 + i * (w + gap)
        b += f"<div class='abs' style='left:{x}px;top:222px;width:{w}px;font-size:35px;font-weight:700;color:{color}'>{group}</div>"
        for j, (name, sig, fix) in enumerate(items):
            inner = (f"<h2 style='font-size:29px;margin-bottom:8px'>{name}</h2>"
                     f"<p style='font-size:23px;color:{MUTED}'><b style='color:{BODY}'>Profile:</b> {sig}</p>"
                     f"<p style='font-size:23px;margin-top:5px'><b style='color:{color}'>Fix:</b> {fix}</p>")
            b += card(x, 284 + j * 212, w, 196, bg, inner, "padding:20px 26px")
    b += (f"<div class='abs' style='left:96px;top:930px;font-size:25px;color:{MUTED};font-style:italic'>"
          "Each strategy names the profiler signal that should trigger it and the code change that removes it.</div>")
    return page("The catalog: 9 memory bottlenecks", "Each one pairs a profiling signature with a fix; Finder and Fixer read the same catalog", b)


# ---------------------------------------------------------------- slide 3 (profile summary)
SUMMARY_LINES = [  # real round-0 summary of the naive W4A16 GEMV kernel (memory suite 2, two-agent run)
    ("h", '"metrics":   37 Nsight Compute counters'),
    ("m", "dram__throughput.avg.pct_of_peak_sustained_elapsed", "20.26 %"),
    ("m", "dram__bytes_read.sum", "1,699,195,392 B"),
    ("m", "smsp__sass_average_data_bytes_per_sector_..._op_ld.pct", "9.03 %"),
    ("m", "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct", "67.43 %"),
    ("m", "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct", "26.71 %"),
    ("m", "lts__t_sector_hit_rate.pct", "93.39 %"),
    ("m", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", "0"),
    ("c", "... 30 more"),
    ("h", '"derived":   5 ratios computed by the harness'),
    ("m", "global_load_sectors_per_request", "7.2"),
    ("m", "global_load_bytes_per_instruction", "230.4 B"),
    ("m", "achieved_dram_bandwidth", "184.6 GB/s"),
    ("c", "... 2 more"),
    ("h", '"launch":   grid, block and occupancy'),
    ("m", "grid 896 · block 256 · registers per thread 29", ""),
]


def slide_summary():
    lines = ""
    for kind, *rest in SUMMARY_LINES:
        if kind == "h":
            lines += f"<div style='color:#93c5fd;font-weight:700;margin-top:14px'>{rest[0]}</div>"
        elif kind == "c":
            lines += f"<div style='color:#9ca3af;padding-left:26px'>{rest[0]}</div>"
        else:
            lines += (f"<div style='display:flex;justify-content:space-between;padding-left:26px'><span>{rest[0]}</span>"
                      f"<span style='color:#fde68a;font-weight:700'>{rest[1]}</span></div>")
    b = (f"<div class='abs mono' style='left:96px;top:216px;width:1066px;height:660px;background:#1f2937;color:#e5e7eb;border-radius:16px;"
         f"padding:14px 30px;font-size:20.5px;line-height:1.72'>{lines}</div>")
    x, w = 1198, 626
    b += card(x, 216, w, 196, BLUE_BG, f"<h2 style='color:{BLUE}'>What is in it</h2><p>37 counters chosen in advance, 5 ratios, "
              "and the launch settings: one number each for the whole kernel.</p>", "padding:22px 28px")
    b += card(x, 432, w, 222, GREEN_BG, f"<h2 style='color:{GREEN}'>How it maps to the catalog</h2><p>9% of each sector used → uncoalesced access. "
              "230 B per load (512 is full) and load-queue stalls → unvectorized loads.</p>", "padding:22px 28px")
    b += card(x, 674, w, 202, ORANGE_BG, f"<h2 style='color:{ORANGE}'>What is left out</h2><p>Per-source-line counters, Nsight's rule findings, "
              "and the other ~1,660 metrics of the full report.</p>", "padding:22px 28px")
    return page("What the Finder saw: a profile summary", "Real summary of the naive W4A16 GEMV kernel (round 0): one number per counter for the whole kernel", b)


# ---------------------------------------------------------------- variants chart (re-timed, data/retime_midterm.json)
import json
import statistics

DATA = HERE / "data"
MID_KERNELS = (("w4a16_gemv", "W4A16 GEMV"), ("paged_attention", "Paged attention"), ("scatter_add", "Scatter-add"), ("spmv", "SpMV"), ("scan", "Scan"))
METHODS = (("two", "Two agents", BLUE), ("single", "Single agent + catalog", ORANGE), ("nocat", "Single agent, no catalog", GREEN),
           ("noprof", "No catalog, no profiling", PURPLE))


def mid_stats():
    """Per kernel and variant: (median, min, max) of the per-repeat speedups over torch.compile."""
    raw = json.loads((DATA / "retime_midterm.json").read_text())
    out = {}
    for key, _ in MID_KERNELS:
        base = [statistics.median(r) for r in raw[key]["compile"]]
        out[key] = {}
        for m, _, _ in METHODS:
            sp = [c / statistics.median(r) for c, r in zip(base, raw[key][m])]
            out[key][m] = (statistics.median(sp), min(sp), max(sp))
    return out, len(raw[MID_KERNELS[0][0]]["compile"])


def slide3():
    stats, repeats = mid_stats()
    s = ""
    legend = "".join(f"<span style='display:inline-flex;align-items:center;margin-right:40px'><i style='display:inline-block;width:24px;height:24px;"
                     f"border-radius:4px;background:{c};margin-right:10px'></i>{n}</span>" for _, n, c in METHODS)
    b = f"<div class='abs' style='left:96px;top:214px;font-size:25px;color:{BODY}'>{legend}</div>"
    pw, gap, y0, y1 = 300, 57, 336, 676
    spread, wins = 0, 0
    for i, (key, kernel) in enumerate(MID_KERNELS):
        vals = [stats[key][m] for m, _, _ in METHODS]
        meds = [v[0] for v in vals]
        spread = max(spread, max(meds) / min(meds) - 1)
        wins += meds.index(max(meds)) == 3
        x = 96 + i * (pw + gap)
        top = 12 if max(meds) > 5 else 1.5
        ticks = (0, 4, 8, 12) if top == 12 else (0, 0.5, 1.0, 1.5)
        ypx = lambda v: y1 - (y1 - y0) * v / top
        for t in ticks:
            s += f"<line x1='{x + 50}' x2='{x + pw}' y1='{ypx(t)}' y2='{ypx(t)}' stroke='{GRID}' stroke-width='2'/>"
            s += f"<text x='{x + 40}' y='{ypx(t) + 7}' text-anchor='end' font-size='21' fill='{MUTED}'>{t:g}×</text>"
        s += f"<line x1='{x + 50}' x2='{x + pw}' y1='{ypx(1)}' y2='{ypx(1)}' stroke='{MUTED}' stroke-width='2' stroke-dasharray='7 6'/>"
        bw = 48
        for j, (med, lo, hi) in enumerate(vals):
            bx = x + 62 + j * (bw + 10)
            cx = bx + bw / 2
            s += f"<path d='M{bx} {y1} V{ypx(med) + 5} q0 -5 5 -5 h{bw - 10} q5 0 5 5 V{y1} z' fill='{METHODS[j][2]}'/>"
            s += (f"<path d='M{cx} {ypx(lo)} V{ypx(hi)} M{cx - 9} {ypx(lo)} h18 M{cx - 9} {ypx(hi)} h18' stroke='#fff' stroke-width='7' fill='none'/>"
                  f"<path d='M{cx} {ypx(lo)} V{ypx(hi)} M{cx - 9} {ypx(lo)} h18 M{cx - 9} {ypx(hi)} h18' stroke='{INK}' stroke-width='3' fill='none'/>")
            s += (f"<text x='{cx}' y='{ypx(hi) - 12}' text-anchor='middle' font-size='20' font-weight='700' fill='{INK}' stroke='#fff' "
                  f"stroke-width='6' paint-order='stroke'>{med:.2f}</text>")
            s += f"<text x='{cx}' y='{y1 + 30}' text-anchor='middle' font-size='17' fill='{BODY}'>{hi:.2f}</text>"
            s += f"<text x='{cx}' y='{y1 + 54}' text-anchor='middle' font-size='17' fill='{BODY}'>{lo:.2f}</text>"
        s += f"<text x='{x + 46}' y='{y1 + 30}' text-anchor='end' font-size='17' fill='{MUTED}'>max</text>"
        s += f"<text x='{x + 46}' y='{y1 + 54}' text-anchor='end' font-size='17' fill='{MUTED}'>min</text>"
        s += f"<line x1='{x + 50}' x2='{x + pw}' y1='{y1}' y2='{y1}' stroke='{INK}' stroke-width='2'/>"
        s += f"<text x='{x + 50 + (pw - 50) / 2}' y='{y1 + 94}' text-anchor='middle' font-size='26' font-weight='700' fill='{INK}'>{kernel}</text>"
    s += f"<text x='96' y='296' font-size='22' fill='{MUTED}'>Speedup over torch.compile (×) · bar = median, line = min–max · dashed line = 1× · each panel has its own scale</text>"
    tail = (f"and the one with <b>no catalog and no profiling</b> is the fastest on {wins} of 5 kernels." if wins >= 3
            else "and which one is fastest changes from kernel to kernel.")
    b += card(96, 812, 1728, 104, GRAY_BG,
              f"<p style='font-size:28px'><b style='color:{ORANGE}'>No variant wins.</b> Within each kernel the four variants differ by at most "
              f"{spread * 100:.0f}%, {tail}</p>", "padding:18px 30px")
    b += (f"<div class='abs' style='left:96px;top:934px;font-size:22px;color:{MUTED};font-style:italic'>"
          f"DeepSeek V4.1 Flash, 10 rounds, one optimization run per bar. Best kernels re-timed together: {repeats} alternating repeats of 30 launches.</div>")
    return page("Every variant landed in the same place", "Removing the catalog or the profile summary did not change the result", b + overlay(s))


# ---------------------------------------------------------------- slide 4
def slide4():
    w = 846
    xl, xr = 96, 978
    b = card(xl, 222, w, 708, GRAY_BG, f"<h2 style='font-size:35px;color:{MUTED}'>Version 1</h2>")
    b += card(xr, 222, w, 708, BLUE_BG, f"<h2 style='font-size:35px;color:{BLUE}'>Version 2 · RLM agents</h2>")
    s = ""
    # timelines: three rounds
    for k, label in enumerate(("round 1", "round 2", "round 3 …")):
        for x0 in (xl, xr):
            s += f"<text x='{x0 + 250 + k * 190 + 75}' y='318' text-anchor='middle' font-size='22' fill='{MUTED}'>{label}</text>"
    for k in range(3):
        x = xl + 250 + k * 190
        s += f"<rect x='{x}' y='334' width='150' height='58' rx='10' fill='#fff' stroke='{MUTED}' stroke-width='2'/>"
        s += f"<text x='{x + 75}' y='371' text-anchor='middle' font-size='22' fill='{BODY}'>new Finder</text>"
        s += f"<rect x='{x}' y='408' width='150' height='58' rx='10' fill='#fff' stroke='{MUTED}' stroke-width='2'/>"
        s += f"<text x='{x + 75}' y='445' text-anchor='middle' font-size='22' fill='{BODY}'>new Fixer</text>"
        x = xr + 250 + k * 190
        s += f"<rect x='{x}' y='408' width='150' height='58' rx='10' fill='#fff' stroke='{MUTED}' stroke-width='2'/>"
        s += f"<text x='{x + 75}' y='445' text-anchor='middle' font-size='22' fill='{BODY}'>new Fixer</text>"
    s += f"<rect x='{xr + 250}' y='334' width='530' height='58' rx='10' fill='{BLUE}'/>"
    s += f"<text x='{xr + 515}' y='372' text-anchor='middle' font-size='24' font-weight='700' fill='#fff'>one Finder, alive for the whole run</text>"
    for x0 in (xl, xr):
        s += f"<text x='{x0 + 30}' y='371' font-size='24' font-weight='700' fill='{INK}'>Finder</text>"
        s += f"<text x='{x0 + 30}' y='445' font-size='24' font-weight='700' fill='{INK}'>Fixer</text>"

    def rows(x0, color, items, step=104):
        out = ""
        for j, (head, text) in enumerate(items):
            out += (f"<div class='abs' style='left:{x0 + 30}px;top:{500 + j * step}px;width:{w - 60}px;font-size:26px;line-height:1.34'>"
                    f"<b style='color:{color}'>{head}</b><br>{text}</div>")
        return out

    b += rows(xl, MUTED, [("Profile", "37-metric summary pasted into the prompt"),
                          ("History", "earlier rounds re-read from the record each round"),
                          ("Working state", "none: every round starts from zero")])
    b += rows(xr, BLUE, [("Profile", "full Nsight report queried in code: ~1,700 metrics,<br>rule findings, per-source-line counters"),
                         ("History", "the Finder's own notes and variables, plus the record"),
                         ], step=122)
    b += (f"<div class='abs mono' style='left:{xr + 30}px;top:716px;width:{w - 60}px;background:#1f2937;color:#e5e7eb;border-radius:12px;"
          "padding:18px 22px;font-size:19px;line-height:1.6;white-space:pre'>"
          "prof = json.load(open(await profile_kernel(6)))\n"
          "dram = prof[\"metrics\"][\"dram__throughput...\"]\n"
          "<span style='color:#9ca3af'># filter rules and hot lines in code   (illustrative)</span></div>")
    b += (f"<div class='abs' style='left:{xr + 30}px;top:862px;width:{w - 60}px;font-size:25px;font-weight:700;color:{BLUE}'>"
          "Data stays in the Python workspace, so the prompt stays small.</div>")
    return page("Version 2: a persistent Finder with the full profile", "Two changes: the Finder lives across rounds, and it reads profile data by running code", b + overlay(s))


# ---------------------------------------------------------------- slide 5
def slide5():
    rows = [
        ("CudaForge", "Judge + Coder", "previous kernel and the Judge's feedback", "fixed list of Nsight metrics"),
        ("Astra", "Test, Profile, Plan, Code", "previous kernel, pass / fail, run time", "execution time"),
        ("STARK", "Plan, Code, Debug", "search tree and leaderboard,<br>rebuilt into each prompt", "run time, compiler diagnostics"),
        ("memopt v1", "Finder + Fixer", "round records, re-read by a new Finder", "37-metric summary"),
    ]
    t = "<tr><th>System</th><th>Agents</th><th>What carries over between rounds</th><th>Hardware feedback</th></tr>"
    for i, r in enumerate(rows):
        bg = GRAY_BG if i % 2 == 0 else "#fff"
        t += f"<tr style='background:{bg}'>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    t += (f"<tr style='background:{BLUE_BG};color:{BLUE};font-weight:700'><td>memopt v2 (ours)</td><td>persistent Finder + Fixer</td>"
          "<td>the Finder's live session:<br>its notes, variables and the records</td><td>full Nsight profile, queried in code</td></tr>")
    b = f"<div class='abs' style='left:96px;top:226px;width:1728px'><table>{t}</table></div>"
    b += card(96, 786, 1728, 110, ORANGE_BG,
              f"<p style='font-size:28px'><b style='color:{ORANGE}'>Why keep the planner alive?</b> It remembers what it tried, what failed and why, "
              "so the next plan builds on its own analysis instead of starting again from a summary.</p>", "padding:18px 30px")
    b += (f"<div class='abs' style='left:96px;top:916px;font-size:21px;color:{MUTED};font-style:italic'>"
          "From each paper's algorithm description (CudaForge arXiv 2511.01884, Astra 2509.07506, STARK 2510.16996); "
          "Astra and STARK do not state how agent sessions are managed.</div>")
    return page("Prior multi-agent systems restart every round", "State is passed forward as a prompt; no planning agent keeps its working session", b)


# ---------------------------------------------------------------- benchmarks and setup
def slide_setup():
    groups = [
        ("Version 1 study · 10 rounds", BLUE, BLUE_BG, [
            ("W4A16 GEMV", "4 × 16,384 inputs → 57,344 outputs; 448 MiB of 4-bit weights"),
            ("Paged attention", "decode over a paged KV cache; 64 sequences, 2.5 GB of keys and values"),
            ("Scatter-add", "4.2M rows added into a 1M × 128 table; skewed, duplicate indices"),
            ("SpMV", "sparse matrix × vector; 16.8M rows, 136M nonzeros"),
            ("Prefix scan", "running sum of 268M 32-bit integers; 1 GiB in, 1 GiB out")]),
        ("Version 2 study · 20 rounds", GREEN, GREEN_BG, [
            ("W4A16 GEMM, m = 64", "64 × 4,096 inputs → 11,008 outputs; 22 MiB of 4-bit weights"),
            ("Split-k GEMM", "1,024 × 1,024 output, 262,144-long sums; two 512 MiB FP16 inputs"),
            ("Decode GEMV, m = 1", "1 × 8,192 input → 28,672 outputs; 448 MiB of FP16 weights")]),
    ]
    t = ""
    for head, color, bg, rows in groups:
        t += f"<tr><td colspan='2' style='background:{bg};color:{color};font-weight:700;font-size:25px;padding:11px 20px'>{head}</td></tr>"
        for name, what in rows:
            t += f"<tr><td style='font-weight:700;white-space:nowrap;width:300px'>{name}</td><td>{what}</td></tr>"
    b = (f"<style>.bm td {{ font-size: 23px; padding: 12px 20px; }}</style>"
         f"<div class='abs bm' style='left:96px;top:212px;width:1150px'><table>{t}</table></div>")
    setup = [
        ("GPU", "NVIDIA RTX 6000 Ada"),
        ("Model", "DeepSeek V4.1 Flash, high reasoning"),
        ("Start", "a naive CUDA kernel; the agents may edit only the kernel file"),
        ("Per round", "one new kernel, up to 3 repairs"),
        ("Correctness", "outputs checked against a reference on hidden inputs"),
        ("Timing", "CUDA events around each launch, after warm-up launches"),
        ("Reported", "best correct kernel, re-timed: median, min and max"),
    ]
    inner = "<h2>Setup</h2>" + "".join(
        f"<p style='font-size:23px;margin-bottom:11px'><b style='color:{INK}'>{k}</b><br>{v}</p>" for k, v in setup)
    b += card(1286, 212, 538, 720, GRAY_BG, inner, "padding:24px 28px")
    b += (f"<div class='abs' style='left:96px;top:776px;width:1150px;font-size:25px;color:{BODY};line-height:1.36'>"
          "All eight kernels are limited by memory, not arithmetic. "
          f"<b style='color:{INK}'>References:</b> torch.compile for version 1; the naive kernel and Marlin for version 2.</div>")
    return page("Benchmarks and setup", "Eight memory-bound kernels, each started from a naive version", b)


# ---------------------------------------------------------------- results (re-timed, data/retime_final.json)
ROWS = (("pf", "Persistent Finder", BLUE), ("single", "Single agent", PURPLE), ("cf", "CudaForge-style", GRAY))


def final_stats():
    """Per kernel/method: (median, min, max) of the per-repeat speedups over the naive kernel, and the naive median in ms."""
    raw = json.loads((DATA / "retime_final.json").read_text())
    raw.update(json.loads((DATA / "retime_w4a16_20rounds.json").read_text()))  # W4A16: best kernel within 20 rounds
    out, naive = {}, {}
    for key, reps in raw.items():
        kernel = key.split("/")[0]
        base = [statistics.median(r) for r in raw[f"{kernel}/naive"]]
        sp = [n / statistics.median(r) for n, r in zip(base, reps)]
        out[key] = (statistics.median(sp), min(sp), max(sp))
        naive[kernel] = statistics.median(base)
    return out, naive, len(raw["decode/pf"]), len(raw["decode/pf"][0])


def slide6():
    st, naive, repeats, launches = final_stats()
    panels = [  # key, title, note, digits, axis max, ticks, reference, verdict
        ("w4a16", "W4A16 GEMM, m = 64", f"naive kernel {naive['w4a16']:.2f} ms · 20 rounds", 0, 140,
         (0, 40, 80, 120), ("marlin", "Marlin"), "Persistent Finder is fastest, and beats Marlin"),
        ("splitk", "Split-k GEMM", f"naive kernel {naive['splitk']:.1f} ms · 20 rounds", 1, 16,
         (0, 4, 8, 12, 16), None, "Timing flips between two speeds; single agent is fastest"),
        ("decode", "Decode GEMV, m = 1", f"naive kernel {naive['decode']:.2f} ms · 20 rounds", 2, 1.6,
         (0, 0.5, 1.0, 1.5), ("ceiling", "memory limit"), "All three tie at the memory limit"),
    ]
    s, b = "", ""
    pw, gap = 548, 42
    for i, (key, title, note, digits, top, ticks, ref, verdict) in enumerate(panels):
        x = 96 + i * (pw + gap)
        b += card(x, 212, pw, 500, GRAY_BG, f"<h2 style='font-size:29px;margin-bottom:2px'>{title}</h2><p style='font-size:21px;color:{MUTED}'>{note}</p>", "padding:20px 24px")
        x0, x1, y0 = x + 24, x + pw - 170, 326
        px = lambda v: x0 + (x1 - x0) * v / top
        fmt = lambda v: f"{v:.{digits}f}"
        for t in ticks:
            s += f"<line x1='{px(t)}' x2='{px(t)}' y1='{y0}' y2='{y0 + 246}' stroke='#d1d5db' stroke-width='2'/>"
            s += f"<text x='{px(t)}' y='{y0 + 274}' text-anchor='middle' font-size='20' fill='{MUTED}'>{t:g}×</text>"
        if ref:
            rv = st[f"{key}/{ref[0]}"][0]
            s += f"<line x1='{px(rv)}' x2='{px(rv)}' y1='{y0 - 4}' y2='{y0 + 246}' stroke='{ORANGE}' stroke-width='3' stroke-dasharray='8 6'/>"
            s += f"<text x='{px(rv) - 10}' y='{y0 - 10}' text-anchor='end' font-size='20' font-weight='700' fill='{ORANGE}'>{ref[1]} {fmt(rv)}×</text>"
        for j, (m, name, color) in enumerate(ROWS):
            med, lo, hi = st[f"{key}/{m}"]
            y = y0 + 6 + j * 82
            yc = y + 46
            s += f"<text x='{x0 + 8}' y='{y + 18}' font-size='21' font-weight='700' fill='{INK}' stroke='{GRAY_BG}' stroke-width='6' paint-order='stroke'>{name}</text>"
            s += f"<path d='M{x0} {y + 28} H{px(med) - 5} q5 0 5 5 v26 q0 5 -5 5 H{x0} z' fill='{color}'/>"
            whisker = f"M{px(lo)} {yc} H{px(hi)} M{px(lo)} {yc - 10} v20 M{px(hi)} {yc - 10} v20"
            s += f"<path d='{whisker}' stroke='{GRAY_BG}' stroke-width='7' fill='none'/><path d='{whisker}' stroke='{INK}' stroke-width='3' fill='none'/>"
            s += (f"<text x='{px(hi) + 14}' y='{y + 42}' font-size='23' font-weight='700' fill='{INK}' stroke='{GRAY_BG}' stroke-width='6' "
                  f"paint-order='stroke'>{fmt(med)}×</text>")
            s += (f"<text x='{px(hi) + 14}' y='{y + 64}' font-size='17' fill='{MUTED}' stroke='{GRAY_BG}' stroke-width='6' paint-order='stroke'>"
                  f"min {fmt(lo)} · max {fmt(hi)}</text>")
        s += f"<line x1='{x0}' x2='{x0}' y1='{y0}' y2='{y0 + 246}' stroke='{INK}' stroke-width='2'/>"
        b += f"<div class='abs' style='left:{x + 24}px;top:646px;width:{pw - 48}px;font-size:24px;font-weight:700;color:{INK}'>{verdict}</div>"
    return page("Result: it helps where there is room to improve", "Speedup over the naive kernel, higher is better · persistent Finder vs single agent vs our CudaForge-style loop", b + overlay(s))


# ---------------------------------------------------------------- RLM vs no RLM on plain GEMM (data/retime_gemm_rlm.json)
def slide_rlm():
    raw = json.loads((DATA / "retime_gemm_rlm.json").read_text())
    naive = statistics.median(statistics.median(r) for k in ("naive_a", "naive_b") for r in raw[k])  # one shared baseline
    rows = []
    for key, name, color in (("norlm", "Without RLM", GRAY), ("rlm", "With RLM", BLUE)):
        med = [statistics.median(r) for r in raw[key]]
        sp = [naive / m for m in med]
        rows.append((name, color, statistics.median(sp), min(sp), max(sp), statistics.median(med)))
    x, w, top = 96, 1010, 7
    b = card(x, 216, w, 470, GRAY_BG, "<h2 style='font-size:29px;margin-bottom:2px'>Plain GEMM, 4096 × 4096 × 4096 (FP16)</h2>"
             f"<p style='font-size:21px;color:{MUTED}'>speedup over the naive kernel ({naive:.2f} ms), higher is better · 10 rounds each</p>", "padding:20px 24px")
    x0, x1, y0 = x + 24, x + w - 250, 330
    px = lambda v: x0 + (x1 - x0) * v / top
    s2 = ""
    for t in range(0, top + 1):
        s2 += f"<line x1='{px(t)}' x2='{px(t)}' y1='{y0}' y2='{y0 + 270}' stroke='#d1d5db' stroke-width='2'/>"
        s2 += f"<text x='{px(t)}' y='{y0 + 300}' text-anchor='middle' font-size='20' fill='{MUTED}'>{t}×</text>"
    for j, (name, color, med, lo, hi, ms) in enumerate(rows):
        y = y0 + 14 + j * 128
        yc = y + 58
        s2 += f"<text x='{x0 + 8}' y='{y + 20}' font-size='23' font-weight='700' fill='{INK}' stroke='{GRAY_BG}' stroke-width='6' paint-order='stroke'>{name}</text>"
        s2 += f"<path d='M{x0} {y + 32} H{px(med) - 5} q5 0 5 5 v42 q0 5 -5 5 H{x0} z' fill='{color}'/>"
        wh = f"M{px(lo)} {yc} H{px(hi)} M{px(lo)} {yc - 12} v24 M{px(hi)} {yc - 12} v24"
        s2 += f"<path d='{wh}' stroke='{GRAY_BG}' stroke-width='7' fill='none'/><path d='{wh}' stroke='{INK}' stroke-width='3' fill='none'/>"
        s2 += f"<rect x='{px(hi) + 10}' y='{y + 26}' width='330' height='64' fill='{GRAY_BG}'/>"
        s2 += f"<text x='{px(hi) + 16}' y='{y + 54}' font-size='27' font-weight='700' fill='{INK}' stroke='{GRAY_BG}' stroke-width='6' paint-order='stroke'>{med:.2f}×</text>"
        s2 += f"<text x='{px(hi) + 16}' y='{y + 80}' font-size='18' fill='{MUTED}' stroke='{GRAY_BG}' stroke-width='6' paint-order='stroke'>min {lo:.2f} · max {hi:.2f} · {ms:.3f} ms</text>"
    s2 += f"<line x1='{x0}' x2='{x0}' y1='{y0}' y2='{y0 + 270}' stroke='{INK}' stroke-width='2'/>"
    cx, cw = 1146, 678
    b += card(cx, 216, cw, 220, GRAY_BG, "<h2>Without RLM</h2><p>The Finder gets the 37-metric profile summary in its prompt.</p>", "padding:22px 28px")
    b += card(cx, 456, cw, 230, BLUE_BG, f"<h2 style='color:{BLUE}'>With RLM</h2><p>The Finder writes code to query the full profile: "
              "~1,700 metrics and per-source-line counters.</p>", "padding:22px 28px")
    return page("With RLM vs without RLM", "Finder + Fixer on plain GEMM: the only change is how the Finder reads the profile", b + overlay(s2))


# ---------------------------------------------------------------- per-round progress (W4A16 GEMM m = 64)
RUNS = HERE.parent.parent / "runs"
TRACES = (("Persistent Finder", BLUE, "20261130T032701Z_w4a16_gemm_m64only_rlm_persistent_finder_v2a_30rounds"),
          ("Single agent", PURPLE, "20261130T032933Z_w4a16_gemm_m64only_rlm_single_agent_v2_30rounds"),
          ("CudaForge-style", GRAY, "20261130T214949Z_final_w4a16_gemm_m64_cudaforge_style_20rounds"))


def trace(run, rounds=20):
    """Speedup over round 0 for rounds 0..rounds, from the run's summary.md; None for a failed round."""
    out = {}
    for line in (RUNS / run / "summary.md").read_text().splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 6 and cells[1].isdigit() and int(cells[1]) <= rounds:
            out[int(cells[1])] = float(cells[6].rstrip("x")) if cells[4] == "True" else None
    return [out[i] for i in range(rounds + 1)]


def slide_progress():
    x0, x1, y0, y1, top = 190, 1290, 850, 250, 125
    px = lambda r: x0 + (x1 - x0) * r / 20
    py = lambda v: y0 - (y0 - y1) * v / top
    s = ""
    for t in (0, 25, 50, 75, 100, 125):
        s += f"<line x1='{x0}' x2='{x1}' y1='{py(t)}' y2='{py(t)}' stroke='{GRID}' stroke-width='2'/>"
        s += f"<text x='{x0 - 16}' y='{py(t) + 8}' text-anchor='end' font-size='23' fill='{MUTED}'>{t}×</text>"
    for r in range(0, 21, 2):
        s += f"<text x='{px(r)}' y='{y0 + 62}' text-anchor='middle' font-size='23' fill='{MUTED}'>{r}</text>"
    s += f"<text x='{(x0 + x1) / 2}' y='{y0 + 104}' text-anchor='middle' font-size='24' fill='{MUTED}'>optimization round</text>"
    marlin = final_stats()[0]["w4a16/marlin"][0]
    s += f"<line x1='{x0}' x2='{x1}' y1='{py(marlin)}' y2='{py(marlin)}' stroke='{ORANGE}' stroke-width='3' stroke-dasharray='10 7'/>"
    s += (f"<text x='{x0 + 12}' y='{py(marlin) - 12}' font-size='23' font-weight='700' fill='{ORANGE}' stroke='#fff' stroke-width='6' "
          f"paint-order='stroke'>Marlin (expert) {marlin:.0f}×</text>")
    b = ""
    for i, (name, color, run) in reversed(list(enumerate(TRACES))):
        tr = trace(run)
        pts = [(r, v) for r, v in enumerate(tr) if v is not None]
        s += f"<path d='M {' L '.join(f'{px(r):.1f} {py(v):.1f}' for r, v in pts)}' fill='none' stroke='{color}' stroke-width='{5 if i == 0 else 3}' stroke-linejoin='round'/>"
        s += "".join(f"<circle cx='{px(r):.1f}' cy='{py(v):.1f}' r='{7 if i == 0 else 6}' fill='{color}' stroke='#fff' stroke-width='2'/>" for r, v in pts[1:])
        fy = y0 + 16 + (0 if i == 1 else 0)
        for r, v in enumerate(tr):
            if v is None:
                s += f"<path d='M{px(r) - 8} {fy - 8} l16 16 M{px(r) + 8} {fy - 8} l-16 16' stroke='{color}' stroke-width='4'/>"
        best, drops = 0.0, 0
        for v in tr[1:]:
            if v is not None:
                drops += v < 0.9 * best
                best = max(best, v)
        failed = sum(v is None for v in tr)
        b += card(1350, 250 + i * 204, 474, 184, GRAY_BG,
                  f"<h2 style='font-size:28px;margin-bottom:6px'><span style='display:inline-block;width:34px;height:8px;border-radius:4px;background:{color};"
                  f"vertical-align:middle;margin-right:12px'></span>{name}</h2>"
                  f"<p style='font-size:23px'>best in 20 rounds: <b style='color:{INK}'>{best:.0f}×</b><br>failed rounds: <b style='color:{INK}'>{failed}</b><br>"
                  f"more than 10% below its best so far: <b style='color:{INK}'>{drops}</b></p>", "padding:16px 22px")
    s += f"<line x1='{x0}' x2='{x1}' y1='{y0}' y2='{y0}' stroke='{INK}' stroke-width='2'/>"
    b += f"<div class='abs' style='left:1350px;top:862px;font-size:23px;color:{MUTED}'>✕ = failed round · one run per method</div>"
    return page("Result: the persistent Finder climbs steadily", "W4A16 GEMM, m = 64 · speedup over the naive kernel after each round, higher is better", b + overlay(s))


SLIDES = {
    "thrib_1_version1_loop": slide1, "thrib_2_strategy_catalog": slide2, "thrib_3_profile_summary": slide_summary,
    "thrib_3b_benchmarks_setup": slide_setup,
    "thrib_4_variant_results": slide3, "thrib_5_version2_persistent_finder": slide4, "thrib_5b_rlm_vs_no_rlm": slide_rlm, "thrib_6_prior_multi_agent": slide5,
    "thrib_7_results": slide_progress, "thrib_8_backup_results_3_kernels": slide6,
}

if __name__ == "__main__":
    HTML.mkdir(exist_ok=True)
    for name, make in SLIDES.items():
        src = HTML / f"{name}.html"
        src.write_text(make(), encoding="utf-8")
        subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                        "--window-size=1920,1080", f"--screenshot={HERE / (name + '.png')}", src.as_uri()],
                       check=True, capture_output=True, timeout=120)
        print("wrote", name + ".png")
