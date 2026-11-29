"""Render all 40 saved memory-suite runs against torch.compile.

Uses the displayed table snapshot, so the chart and table keep identical values.
Run: python3 scripts/render_memory_results_bars.py
"""
from html import escape
from html.parser import HTMLParser
import math
from pathlib import Path
import re
import subprocess

from make_slides import BLUE, ORANGE, AQUA, VIOLET, INK, INK2, LINE, SURFACE, OUT, CHROME, page


class TableRows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.row = []
        elif tag == 'td' and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == 'td' and self.cell is not None:
            self.row.append(''.join(self.cell).strip())
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None


def load_snapshot():
    parser = TableRows()
    parser.feed((OUT / 'html/08_memory_results_table.html').read_text())
    data = {}
    kernel = None
    for row in parser.rows:
        if len(row) == 6:
            kernel, model, *cells = row
        else:
            assert len(row) == 5
            model, *cells = row
        pairs = [tuple(map(float, re.findall(r'([0-9]+\.[0-9]+)×', c))) for c in cells]
        assert len(pairs) == 4 and all(len(p) == 2 for p in pairs)
        data.setdefault(kernel, {})[model] = pairs
    assert len(data) == 5 and all(set(models) == {'DeepSeek', 'Haiku'} for models in data.values())
    return data


COLORS = [BLUE, ORANGE, AQUA, VIOLET]
METHODS = ['Two agents', 'Single + catalog', 'Single, no catalog', 'No catalog, no profiling']


def detailed_chart(data):
    out = ['<svg width="1728" height="700" viewBox="0 0 1728 700" '
           'xmlns="http://www.w3.org/2000/svg" font-family="Inter, sans-serif">', '<defs>']
    for i, color in enumerate(COLORS):
        out.append(f'<pattern id="haiku{i}" width="7" height="7" patternUnits="userSpaceOnUse" '
                   f'patternTransform="rotate(35)"><rect width="7" height="7" fill="{color}"/>'
                   '<rect width="2" height="7" fill="#fff" opacity="0.65"/></pattern>')
    out.append('</defs>')
    recorded = []
    for panel, title, maximum in [(1, 'Speedup vs torch.compile', 16)]:
        offset = 0
        top, bottom = 100, 630
        left, right = 88, 1708
        ymin = 0.5
        def y(value):
            return bottom - math.log(value / ymin) / math.log(maximum / ymin) * (bottom - top)
        out.append(f'<text x="0" y="{offset + 28}" font-size="25" font-weight="700" fill="{INK}">{title}</text>')
        out.append(f'<text x="1708" y="{offset + 28}" text-anchor="end" font-size="19" fill="{INK2}">Log scale · higher is better</text>')
        for tick in (0.5, 1, 2, 5, 10, 20):
            if tick > maximum:
                continue
            yy = y(tick)
            parity = tick == 1
            out.append(f'<line x1="{left}" x2="{right}" y1="{yy:.2f}" y2="{yy:.2f}" '
                       f'stroke="{INK2 if parity else LINE}" stroke-width="{2 if parity else 1}" '
                       + ('stroke-dasharray="6 5"' if parity else '') + '/>')
            out.append(f'<text x="{left - 15}" y="{yy + 6:.2f}" text-anchor="end" font-size="19" fill="{INK2}">{tick:g}×</text>')
        group_width = (right - left) / len(data)
        bar_width, model_gap, method_gap = 26, 3, 12
        span = 4 * (2 * bar_width + model_gap) + 3 * method_gap
        for ki, (kernel, models) in enumerate(data.items()):
            center = left + (ki + 0.5) * group_width
            start = center - span / 2
            for method, color in enumerate(COLORS):
                for mi, model in enumerate(('DeepSeek', 'Haiku')):
                    value = models[model][method][panel]
                    recorded.append(value)
                    xx = start + method * (2 * bar_width + model_gap + method_gap) + mi * (bar_width + model_gap)
                    yy = y(value)
                    fill = color if mi == 0 else f'url(#haiku{method})'
                    out.append(f'<rect class="result-bar" x="{xx:.2f}" y="{yy:.2f}" width="{bar_width}" '
                               f'height="{bottom - yy:.2f}" rx="2" fill="{fill}" stroke="{color}" stroke-width="0.6">'
                               f'<title>{escape(kernel)} · {escape(model)} · {escape(METHODS[method])}: {value:.2f}×</title></rect>')
                    tx, ty = xx + bar_width / 2, yy - 7
                    out.append(f'<text class="result-value" x="{tx:.2f}" y="{ty:.2f}" '
                               f'transform="rotate(-55 {tx:.2f} {ty:.2f})" font-size="17" font-weight="600" fill="{INK}">{value:.2f}×</text>')
            out.append(f'<text x="{center:.2f}" y="{bottom + 33}" font-size="22" fill="{INK}" '
                       f'text-anchor="middle" class="mono">{escape(kernel)}</text>')
        out.append(f'<line x1="{left}" x2="{right}" y1="{bottom}" y2="{bottom}" stroke="{INK2}"/>')
    out.append('</svg>')
    expected = [pair[1] for models in data.values()
                for method in range(4) for model in ('DeepSeek', 'Haiku') for pair in [models[model][method]]]
    assert recorded == expected and len(recorded) == 40
    return ''.join(out)


def main():
    data = load_snapshot()
    keys = ''.join(f'<span class="key"><i style="background:{color}"></i>{escape(method)}</span>'
                   for method, color in zip(METHODS, COLORS))
    legend = f'''<div class="methods">{keys}</div>
<div class="models"><span class="key"><i style="background:{INK2}"></i>DeepSeek: solid</span>
<span class="key"><i style="background:repeating-linear-gradient(125deg,{INK2} 0 4px,#ccc 4px 6px)"></i>Haiku: hatched</span>
<span>Each method has two adjacent bars: DeepSeek, then Haiku.</span></div>'''
    body = f'<div style="margin-top:22px">{legend}{detailed_chart(data)}<div class="note">40 runs · 8 per kernel · Dashed line = parity (1×).</div></div>'
    css = '''.methods {display:flex;gap:38px;font-size:22px;color:#52514e;}
.key {display:inline-flex;align-items:center;gap:9px;white-space:nowrap;}
.key i {display:inline-block;width:20px;height:20px;border-radius:3px;}
.models {display:flex;gap:30px;align-items:center;font-size:19px;color:#52514e;margin:13px 0 6px;}
.note {font-size:21px;color:#52514e;margin-top:0;}
'''
    content = page('8a', 'Speedup vs torch.compile',
                   'Speedup vs torch.compile · All four agent configurations and both models', body, css)
    html_path = OUT / 'html/08_memory_results_bars.html'
    html_path.write_text(content)
    png_path = OUT / '08_memory_results_bars.png'
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
                    '--force-device-scale-factor=1', '--window-size=1920,1080',
                    f'--screenshot={png_path}', html_path.as_uri()], check=True, capture_output=True, timeout=60)
    print(f'{png_path}\nVerified: 40 bars match the torch.compile speedups in the table.')


if __name__ == '__main__':
    main()
