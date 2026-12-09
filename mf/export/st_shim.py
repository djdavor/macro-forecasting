"""A minimal stand-in for the `streamlit` module that renders a page to static HTML.

The app pages call st.markdown, st.plotly_chart, st.tabs ... With this shim the same
page code writes HTML instead. Widgets return their default value (or an override),
and the shim records the values used, so the static page says which settings it shows.
"""
from __future__ import annotations

import html
import itertools
import re
import types
from contextlib import contextmanager

import markdown as md
import pandas as pd

_ids = itertools.count()
OVERRIDES: dict = {}


def _uid(p="e"):
    return f"{p}{next(_ids)}"


def render_md(text: str) -> str:
    """Markdown -> HTML, keeping $...$ and $$...$$ untouched for MathJax."""
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"MATHX{len(store) - 1}X"

    t = re.sub(r"\$\$.*?\$\$", keep, text, flags=re.S)
    t = re.sub(r"(?<!\\)\$[^$\n]+?\$", keep, t)
    out = md.markdown(t, extensions=["tables"])
    for i, s in enumerate(store):
        out = out.replace(f"MATHX{i}X", html.escape(s, quote=False))
    return out


class Container:
    def __init__(self, kind="div"):
        self.kind = kind
        self.parts: list = []

    def add(self, x):
        self.parts.append(x)

    def html(self) -> str:
        return "".join(p.html() if isinstance(p, Container) else p for p in self.parts)

    def __enter__(self):
        _STACK.append(self)
        return self

    def __exit__(self, *a):
        _STACK.pop()

    # allow `with st.sidebar:` and `st.sidebar.header(...)`
    def __getattr__(self, name):
        fn = globals().get(name)
        if fn is None or not callable(fn):
            raise AttributeError(name)

        def call(*a, **k):
            with self:
                return fn(*a, **k)
        return call


class Tabs(Container):
    def __init__(self, labels):
        super().__init__()
        self.labels = labels
        self.children = [Container() for _ in labels]

    def html(self):
        gid = _uid("tabs")
        btn = "".join(f'<button class="tab{" active" if i == 0 else ""}" onclick="showTab(\'{gid}\',{i},this)">{html.escape(str(l))}</button>'
                      for i, l in enumerate(self.labels))
        panes = "".join(f'<div class="pane" id="{gid}-{i}" style="display:{"block" if i == 0 else "none"}">{c.html()}</div>'
                        for i, c in enumerate(self.children))
        return f'<div class="tabs"><div class="tabbar">{btn}</div>{panes}</div>'


class Columns(Container):
    def __init__(self, n):
        super().__init__()
        self.children = [Container() for _ in range(n)]

    def html(self):
        return '<div class="cols">' + "".join(f'<div class="col">{c.html()}</div>' for c in self.children) + "</div>"


class Expander(Container):
    def __init__(self, label, expanded):
        super().__init__()
        self.label, self.expanded = label, expanded

    def html(self):
        return f'<details {"open" if self.expanded else ""}><summary>{html.escape(self.label)}</summary>{super().html()}</details>'


ROOT = Container()
SIDEBAR = Container()
_STACK: list[Container] = [ROOT]
sidebar = SIDEBAR
session_state: dict = {}


def reset():
    global ROOT, SIDEBAR, sidebar
    ROOT, SIDEBAR = Container(), Container()
    sidebar = SIDEBAR
    globals()["sidebar"] = SIDEBAR
    _STACK[:] = [ROOT]
    session_state.clear()


def _cur():
    return _STACK[-1]


# ---- output elements -------------------------------------------------------
def set_page_config(**_):
    pass


def title(t):
    _cur().add(f"<h1>{html.escape(t)}</h1>")


def header(t):
    _cur().add(f"<h3>{html.escape(t)}</h3>")


def subheader(t):
    _cur().add(f"<h3>{html.escape(t)}</h3>")


def markdown(t, **_):
    _cur().add(f'<div class="md">{render_md(t)}</div>')


def caption(t, **_):
    _cur().add(f'<div class="caption">{render_md(str(t))}</div>')


def write(*a, **_):
    for x in a:
        if isinstance(x, pd.DataFrame):
            dataframe(x)
        else:
            markdown(str(x))


def info(t):
    _cur().add(f'<div class="box info">{render_md(t)}</div>')


def warning(t):
    _cur().add(f'<div class="box warn">{render_md(t)}</div>')


def error(t):
    _cur().add(f'<div class="box err">{render_md(str(t))}</div>')


def code(t, **_):
    _cur().add(f"<pre>{html.escape(t)}</pre>")


def plotly_chart(fig, **_):
    fig.update_layout(template="plotly_white")
    _cur().add('<div class="chart">' + fig.to_html(full_html=False, include_plotlyjs=False,
                                                   config={"displaylogo": False, "responsive": True}) + "</div>")


def dataframe(df, **_):
    if hasattr(df, "to_html") and not isinstance(df, pd.DataFrame):  # Styler
        h = df.format(precision=2).to_html()
    else:
        d = df.copy()
        h = d.to_html(classes="tbl", na_rep="", float_format=lambda v: f"{v:,.3f}".rstrip("0").rstrip("."),
                      index=not _.get("hide_index", False), border=0)
    _cur().add(f'<div class="tblwrap">{h}</div>')


def metric(label, value, delta=None, **_):
    _cur().add(f'<div class="metric"><div class="ml">{html.escape(label)}</div><div class="mv">{html.escape(str(value))}</div>'
               f'<div class="md2">{html.escape(str(delta or ""))}</div></div>')


# ---- layout ----------------------------------------------------------------
def tabs(labels):
    t = Tabs(labels)
    _cur().add(t)
    return t.children


def columns(spec, **_):
    n = spec if isinstance(spec, int) else len(spec)
    c = Columns(n)
    _cur().add(c)
    return c.children


def expander(label, expanded=False):
    e = Expander(label, expanded)
    _cur().add(e)
    return e


@contextmanager
def spinner(*_a, **_k):
    yield


# ---- widgets: return defaults, record the value ----------------------------
def _record(label, value, key):
    if key in OVERRIDES:
        value = OVERRIDES[key]
    if key:
        session_state[key] = value
    shown = ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else value
    _cur().add(f'<div class="widget"><span>{html.escape(str(label))}:</span> <b>{html.escape(str(shown))}</b></div>')
    return value


def slider(label, min_value=None, max_value=None, value=None, step=None, key=None, help=None, **_):
    return _record(label, value if value is not None else min_value, key)


def number_input(label, min_value=None, max_value=None, value=None, step=None, key=None, **_):
    return _record(label, value, key)


def selectbox(label, options, index=0, format_func=None, key=None, **_):
    options = list(options)
    v = OVERRIDES.get(key, options[index] if options else None)
    _record(label, format_func(v) if format_func else v, None)
    if key:
        session_state[key] = v
    return v


def radio(label, options, index=0, format_func=None, key=None, **_):
    return selectbox(label, options, index, format_func, key)


def multiselect(label, options, default=None, format_func=None, key=None, **_):
    v = list(OVERRIDES.get(key, default or []))
    _record(label, [format_func(x) if format_func else x for x in v], None)
    if key:
        session_state[key] = v
    return v


def checkbox(label, value=False, key=None, **_):
    return _record(label, value, key)


def button(*_a, **_k):
    return False


# ---- misc ------------------------------------------------------------------
def cache_data(fn=None, **_):
    if fn is None:
        return lambda f: f
    return fn


cache_resource = cache_data
column_config = types.SimpleNamespace(CheckboxColumn=lambda *a, **k: None)
