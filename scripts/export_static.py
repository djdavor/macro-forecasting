"""Export the app as static HTML pages (default settings) into docs/.

Usage:  python scripts/export_static.py [--fast]
--fast skips the slow machine-learning models (random forest, boosting, QRF).

The static site shows every page with the default slider values. For the
interactive version (sliders, back-tests) run `streamlit run app/main.py`.
"""
from __future__ import annotations

import html
import runpy
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")

from mf.export import st_shim  # noqa: E402

sys.modules["streamlit"] = st_shim  # the app code now writes HTML

from mf.data import store  # noqa: E402
from mf.topics import topic  # noqa: E402
from mf.ui import components  # noqa: E402

OUT = ROOT / "docs"
VIEWS = ROOT / "app" / "views"
TOPICS = ["growth", "inflation", "rates", "policy", "fiscal"]
OTHER = [("scenarios", "Macro scenarios"), ("trends", "Structural trends"), ("papers", "Papers"),
         ("data_status", "Data status")]
SLOW = {"rf", "gbm", "qrf"}

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;color:#1d2733;background:#fafbfc}
header{background:#1f3b57;color:#fff;padding:10px 24px;position:sticky;top:0;z-index:10}
header a{color:#dfe8f1;margin-right:16px;text-decoration:none;font-size:14px}header a.on{color:#fff;font-weight:600;border-bottom:2px solid #d1495b}
.sub{background:#eef2f6;padding:8px 24px;font-size:13px}.sub a{margin-right:14px;color:#1f3b57}.sub a.on{font-weight:700}
main{max-width:1250px;margin:0 auto;padding:16px 24px 60px}
h1{font-size:30px;margin:12px 0 4px}h3{margin-top:22px}
.caption{color:#5b6b7c;font-size:13px}.caption p{margin:4px 0}
.banner{background:#fff6e5;border:1px solid #f0d9a8;padding:8px 12px;border-radius:6px;font-size:13px;margin:10px 0}
.settings{background:#f1f4f7;border-radius:6px;padding:8px 12px;margin:10px 0;font-size:13px;display:flex;flex-wrap:wrap;gap:4px 18px}
.widget{font-size:13px;margin:2px 0}.widget span{color:#5b6b7c}
.tabbar{display:flex;flex-wrap:wrap;border-bottom:1px solid #d5dde5;margin:12px 0}
.tab{background:none;border:none;padding:8px 12px;cursor:pointer;font-size:14px;color:#33475b}
.tab.active{color:#d1495b;border-bottom:2px solid #d1495b;font-weight:600}
.cols{display:flex;gap:20px;flex-wrap:wrap}.col{flex:1;min-width:320px}
details{background:#fff;border:1px solid #e1e7ee;border-radius:6px;padding:6px 14px;margin:8px 0}
summary{cursor:pointer;font-weight:600;font-size:14px}
.tblwrap{overflow-x:auto;margin:6px 0 14px}table{border-collapse:collapse;font-size:12.5px;background:#fff}
th,td{border-bottom:1px solid #e6ebf0;padding:4px 10px;text-align:right}th{background:#f3f6f9}
.box{padding:8px 12px;border-radius:6px;margin:8px 0;font-size:13px}.info{background:#eaf3fb}.warn{background:#fff6e5}.err{background:#fdecee}
.metric{display:inline-block;margin-right:30px}.ml{font-size:13px;color:#5b6b7c}.mv{font-size:28px}.md2{font-size:13px;color:#2a9d8f}
.chart{background:#fff;margin:6px 0}
hr{border:none;border-top:1px solid #dde3e9;margin:22px 0 8px}
"""
JS = """
function showTab(g,i,b){var k=0,p;while((p=document.getElementById(g+'-'+k))){p.style.display=(k==i)?'block':'none';k++;}
var bs=b.parentNode.children;for(var j=0;j<bs.length;j++)bs[j].classList.remove('active');b.classList.add('active');
var pane=document.getElementById(g+'-'+i);pane.querySelectorAll('.js-plotly-plot').forEach(function(d){Plotly.Plots.resize(d);});
if(window.MathJax&&MathJax.typesetPromise)MathJax.typesetPromise([pane]);}
"""


def nav(active: str) -> str:
    links = [("index.html", "Overview", "overview")]
    links += [(f"{t}.html", topic(t)["title"], t) for t in TOPICS]
    links += [(f"{k}.html", lab, k) for k, lab in OTHER]
    return "<header>" + "".join(
        f'<a href="{h}" class="{"on" if k == active else ""}">{html.escape(l)}</a>' for h, l, k in links) + "</header>"


def page(title: str, active: str, body: str, sub: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    snap = store.meta().get("updated", "")[:16]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)} - Macro forecasting lab</title>
<script src="assets/plotly.min.js"></script>
<script>window.MathJax={{tex:{{inlineMath:[['$','$']],displayMath:[['$$','$$']]}},svg:{{fontCache:'global'}}}};</script>
<script async src="assets/tex-svg.js"></script>
<style>{CSS}</style><script>{JS}</script></head><body>{nav(active)}{sub}<main>
<div class="banner">Static version with the default settings (exported {stamp}; data snapshot {snap}).
For the interactive app with sliders and back-tests, run <code>streamlit run app/main.py</code> (see the README).</div>
{body.replace("Press the button to start.", "This needs the interactive app (streamlit run app/main.py).")}</main></body></html>"""


def run_view(path: Path, overrides: dict | None = None) -> tuple[str, str]:
    st_shim.reset()
    st_shim.OVERRIDES.clear()
    st_shim.OVERRIDES.update(overrides or {})
    runpy.run_path(str(path), run_name="__main__")
    return st_shim.ROOT.html(), st_shim.SIDEBAR.html()


def main():
    fast = "--fast" in sys.argv
    OUT.mkdir(exist_ok=True)
    assets = OUT / "assets"
    assets.mkdir(exist_ok=True)
    import shutil

    import plotly

    shutil.copy(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", assets / "plotly.min.js")
    if not (assets / "tex-svg.js").exists():
        print("Note: docs/assets/tex-svg.js (MathJax 3) is missing; equations will show as LaTeX source.")
    (OUT / ".nojekyll").write_text("")
    if fast:
        orig = components.render_topic

        def patched(name):
            t = topic(name)
            for v in t["variables"]:
                v["models"] = [m for m in v["models"] if m not in SLOW]
            return orig(name)
        components.render_topic = patched
    # overview
    body, _ = run_view(VIEWS / "overview.py")
    (OUT / "index.html").write_text(page("Overview", "overview", body))
    for name in TOPICS:
        t = topic(name)
        for j, v in enumerate(t["variables"]):
            t0 = time.time()
            body, side = run_view(VIEWS / f"{name}.py", {f"{name}:var": v["key"]})
            sub = '<div class="sub">' + "".join(
                f'<a href="{name if k == 0 else name + "-" + w["key"]}.html" class="{"on" if w["key"] == v["key"] else ""}">'
                f'{html.escape(w["label"])}</a>' for k, w in enumerate(t["variables"])) + "</div>"
            # put the settings used (sidebar) under the title
            body = body.replace("</h1>", "</h1>" + f'<div class="settings">{side}</div>', 1)
            fname = f"{name}.html" if j == 0 else f"{name}-{v['key']}.html"
            (OUT / fname).write_text(page(f"{t['title']}: {v['label']}", name, body, sub))
            print(f"{fname:40s} {time.time() - t0:6.1f}s", flush=True)
    for key, lab in OTHER:
        body, _ = run_view(VIEWS / f"{key}.py")
        (OUT / f"{key}.html").write_text(page(lab, key, body))
        print(f"{key}.html", flush=True)


if __name__ == "__main__":
    main()
