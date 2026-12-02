"""Build the technical report (LaTeX source + PDF).

Usage:  python build.py <logo_dir> [--no-pdf]

Reads the decision tables, the reference configuration and the engine sources
of this repository, fills the LaTeX templates in this folder (part*.tex) and
writes docs/presentations/technical-report/technical-report.tex, then compiles
it twice with LuaLaTeX (fonts are loaded from C:/Windows/Fonts).
"""
from __future__ import annotations

import csv
import re
import shutil
import subprocess
import sys
from collections import Counter, OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OUT = REPO / "docs" / "presentations" / "technical-report"
MAT = REPO / "specs" / "behavior" / "matrices"


# --------------------------------------------------------------------- escaping
_TEX = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "#": r"\#", "$": r"\$",
    "%": r"\%", "&": r"\&", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "_": r"\_", "<": r"\textless{}", ">": r"\textgreater{}",
}


def esc(s: str) -> str:
    return "".join(_TEX.get(c, c) for c in s)


def rich(s: str) -> str:
    """Escape, then typeset `code` spans and error codes in the code style."""
    parts = re.split(r"(`[^`]+`)", s)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`"):
            out.append(r"\code{" + esc(p[1:-1]) + "}")
        else:
            t = esc(p)
            t = re.sub(r"\b([EWI])-([A-Z]+)-(\d{3})\b", r"\\ec{\1-\2-\3}", t)
            out.append(t)
    return "".join(out)


def read_csv(name: str) -> list[dict[str, str]]:
    with open(MAT / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------- code highlighting
_VB = {"\\": r"\BS{}", "{": r"\LB{}", "}": r"\RB{}"}


def vb(s: str) -> str:
    return "".join(_VB.get(c, c) for c in s)


def _yaml_value(v: str) -> str:
    out, i = [], 0
    for m in re.finditer(r'"[^"]*"|\b(?:true|false|null)\b|(?<![\w.-])-?\d+(?:\.\d+)?(?:e-?\d+)?\b', v):
        out.append(vb(v[i:m.start()]))
        tok = m.group(0)
        out.append((r"\YS{" if tok.startswith('"') else r"\YN{") + vb(tok) + "}")
        i = m.end()
    out.append(vb(v[i:]))
    return "".join(out)


def yaml_line(line: str) -> str:
    # split off a comment that is not inside quotes
    code, comment, inq = line, "", False
    for i, c in enumerate(line):
        if c == '"':
            inq = not inq
        elif c == "#" and not inq and (i == 0 or line[i - 1] in " \t"):
            code, comment = line[:i], line[i:]
            break
    m = re.match(r"^(\s*(?:-\s+)?)([A-Za-z_][\w.-]*)(:)(.*)$", code)
    if m:
        body = vb(m.group(1)) + r"\YK{" + vb(m.group(2)) + "}" + m.group(3) + _yaml_value(m.group(4))
    else:
        body = _yaml_value(code)
    if comment:
        body += r"\YC{" + vb(comment) + "}"
    return body


def yaml_block(text: str, title: str = "pipeline_config.yaml", breakable: bool = False) -> str:
    lines = [yaml_line(l) for l in text.strip("\n").splitlines()]
    env = "yamlboxb" if breakable else "yamlbox"
    return (f"\\begin{{{env}}}{{{esc(title)}}}\n\\begin{{Verbatim}}[commandchars=\\\\\\{{\\}}]\n"
            + "\n".join(lines) + f"\n\\end{{Verbatim}}\n\\end{{{env}}}\n")


def shell_block(cmds: list[str], title: str = "Command line") -> str:
    out = []
    for c in cmds:
        if c.startswith("#"):
            out.append(r"\SC{" + vb(c) + "}")
        elif c.startswith("  "):
            out.append("    " + vb(c.strip()))
        else:
            out.append(r"\SP{>} " + vb(c))
    return (f"\\begin{{cmdbox}}{{{esc(title)}}}\n\\begin{{Verbatim}}[commandchars=\\\\\\{{\\}}]\n"
            + "\n".join(out) + "\n\\end{Verbatim}\n\\end{cmdbox}\n")


def code_block(text: str, title: str) -> str:
    return (f"\\begin{{codebox}}{{{esc(title)}}}\n\\begin{{Verbatim}}\n" + text.strip("\n")
            + "\n\\end{Verbatim}\n\\end{codebox}\n")


# ------------------------------------------------------------------- TikZ flows
def flow(steps, gap=4.0, total=170.0, loop=None, minlines=None) -> str:
    """steps = [(title, [lines], colour)]; returns a centred TikZ picture."""
    n = len(steps)
    w = (total - gap * (n - 1)) / n
    lines = max(len(s[1]) for s in steps) if minlines is None else minlines
    h = 3.2 + 3.9 * lines
    o = [r"\begin{center}\begin{tikzpicture}[font=\sffamily]"]
    for i, (title, body, col) in enumerate(steps):
        x = i * (w + gap) + w / 2
        o.append(
            f"\\node[ftitle, fill={col}, minimum width={w:.2f}mm, text width={w - 2:.2f}mm] (t{i}) at ({x:.2f}mm,0) {{{title}}};")
        txt = r"\\ ".join(body)
        o.append(
            f"\\node[fbody, draw={col}, minimum width={w:.2f}mm, text width={w - 3:.2f}mm, minimum height={h:.1f}mm, anchor=north] (b{i}) at (t{i}.south) {{{txt}}};")
    for i in range(n - 1):
        o.append(f"\\draw[farrow] (b{i}.east |- t{i}.south) ++(0,-{h / 2:.1f}mm) -- ++({gap:.2f}mm,0);")
    if loop:
        a, b, label = loop
        o.append(f"\\draw[floop] (b{a}.south) -- ++(0,-5mm) -| (b{b}.south);")
        o.append(f"\\node[anchor=north, font=\\scriptsize\\color{{terngray}}] at ($(b{a}.south)!0.5!(b{b}.south)+(0,-5mm)$) {{{label}}};")
    o.append(r"\end{tikzpicture}\end{center}")
    return "\n".join(o)


# ------------------------------------------------------------------- data tables
def tbl_errors() -> str:
    rows = read_csv("error-policy.csv")
    sev = {"error": r"\sevE", "warning": r"\sevW", "info": r"\sevI"}
    out = []
    for r in rows:
        out.append(
            f"\\ec{{{r['code']}}} & {sev[r['severity']]} & {esc(r['detected_in'])} & {rich(r['condition'])} & {rich(r['behavior'])} \\\\")
    return "\n".join(out)


def tbl_estimators() -> str:
    out = []
    for r in read_csv("estimator-registry.csv"):
        roles = ", ".join(r["allowed_roles"].split("|"))
        det = rich(r["deterministic_settings"].replace("; ", ", ")) if r["deterministic_settings"] else "--"
        yes = lambda v: r"\yes" if v == "true" else r"\no"
        out.append(
            f"\\code{{{esc(r['name'])}}} & {esc(r['library'])} & {esc(r['min_version'])} & {esc(roles)} & "
            f"{yes(r['tree_based'])} & {yes(r['native_missing'])} & {yes(r['sample_weight'])} & "
            f"{('\\code{' + esc(r['seed_param']) + '}') if r['seed_param'] else '--'} & {det} \\\\")
    return "\n".join(out)


def tbl_estimator_notes() -> str:
    out = []
    for r in read_csv("estimator-registry.csv"):
        if r["notes"]:
            out.append(f"\\item \\code{{{esc(r['name'])}}}: {rich(r['notes'])}.")
    return "\n".join(out)


def tbl_operations() -> str:
    out = []
    for r in read_csv("derived-feature-operations.csv"):
        st = r"\yes" if r["stateful"] == "true" else r"\no"
        out.append(
            f"\\code{{{esc(r['operation'])}}} & {esc(r['arity'])} & {rich(r['input_types'].replace('|', ' | '))} & "
            f"{esc(r['output_type'])} & {st} & {rich(r['params']) or '--'} & {rich(r['definition'])} & {rich(r['invalid_values']) or '--'} \\\\")
    return "\n".join(out)


def tbl_varopts() -> str:
    out = []
    for r in read_csv("variable-option-compatibility.csv"):
        f = lambda k: rich(r[k].replace("|", ", ")) if r[k] else "--"
        out.append(
            f"\\code{{{esc(r['type'])}}} & {f('allowed_dependency')} & {f('allowed_imputation')} & {f('default_imputation')} & "
            f"{f('allowed_scaler')} & {f('allowed_encoding')} & {f('min_max_allowed')} & {f('categories')} & {f('other_options')} \\\\")
    return "\n".join(out)


def tbl_plots() -> str:
    out = []
    for r in read_csv("plot-type-compatibility.csv"):
        out.append(
            f"\\code{{{esc(r['plot_type'])}}} & {esc(r['section'])} & \\code{{{esc(r['role'])}}} & "
            f"{esc(r['allowed_variable_types'].replace('|', ', '))} & {rich(r['large_data_fallback']) or '--'} \\\\")
    return "\n".join(out)


def tbl_splitcv() -> str:
    rows = read_csv("split-cv-compatibility.csv")
    methods = list(OrderedDict.fromkeys(r["cv_method"] for r in rows))
    splits = list(OrderedDict.fromkeys(r["split_strategy"] for r in rows))
    cell = {(r["split_strategy"], r["cv_method"]): r for r in rows}
    out = [r"\rowcolor{steel}\color{white}\thd{split \textbackslash{} CV method} & " + " & ".join(
        r"\color{white}\thd{" + esc(m) + "}" for m in methods) + r" \\"]
    for s in splits:
        cs = []
        for m in methods:
            r = cell[(s, m)]
            if r["verdict"] == "allowed":
                cs.append(r"\cellcolor{tgreen!18}\textbf{allowed}")
            elif r["verdict"] == "warn":
                cs.append(r"\cellcolor{ternorange!25}\textbf{warn} \ec{" + r["code"] + r"}\newline{\scriptsize " + esc(r["reason"]) + "}")
            else:
                cs.append(r"\cellcolor{ternred!16}\textbf{error} \ec{" + r["code"] + r"}\newline{\scriptsize " + esc(r["reason"]) + "}")
        out.append(r"\code{" + esc(s) + "} & " + " & ".join(cs) + r" \\")
    return "\n".join(out)


def tbl_metric_direction() -> str:
    out = []
    for r in read_csv("metric-direction.csv"):
        g = r["greater_is_better"]
        g = r"\yes{} higher" if g == "true" else (r"\no{} lower" if g == "false" else esc(g))
        out.append(f"\\code{{{esc(r['metric'])}}} & {g} & {rich(r['notes']) or '--'} \\\\")
    return "\n".join(out)


def tbl_oor() -> str:
    out = []
    for r in read_csv("out-of-range-actions.csv"):
        out.append(
            f"\\code{{{esc(r['out_of_range_action'])}}} & {rich(r['training_effect_on_value'])} & {rich(r['training_effect_on_row'])} & {rich(r['inference_effect'])} \\\\")
    return "\n".join(out)


# ---------------------------------------------------------------- measured facts
def facts() -> dict[str, str]:
    errs = read_csv("error-policy.csv")
    sev = Counter(r["severity"] for r in errs)
    area = Counter(r["code"].split("-")[1] for r in errs)
    by_area_sev: dict[str, Counter] = {}
    for r in errs:
        by_area_sev.setdefault(r["code"].split("-")[1], Counter())[r["severity"]] += 1
    est = read_csv("estimator-registry.csv")
    libs = Counter(r["library"] for r in est)
    src = REPO / "src" / "ml_cycle"
    layers = OrderedDict([
        ("core/domain", "core/domain"), ("core/use\\_cases", "core/use_cases"), ("core/ports", "core/ports"),
        ("adapters/inbound", "adapters/inbound"), ("adapters/outbound", "adapters/outbound"), ("shared", "shared")])
    loc = OrderedDict()
    for label, rel in layers.items():
        loc[label] = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in (src / rel).rglob("*.py"))
    total = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in src.rglob("*.py")
                if "generated" not in p.parts)
    modules = []
    for p in sorted(src.rglob("*.py")):
        if "generated" in p.parts or p.name == "__init__.py" and p.stat().st_size == 0:
            continue
        n = len(p.read_text(encoding="utf-8").splitlines())
        if n:
            modules.append((p.relative_to(src).as_posix(), n))
    ref = (REPO / "tests" / "fixtures" / "valid" / "pipeline_config.yaml").read_text(encoding="utf-8")
    f = {
        "N_CODES": str(len(errs)), "N_E": str(sev["error"]), "N_W": str(sev["warning"]), "N_I": str(sev["info"]),
        "N_EST": str(len(est)), "N_OPS": str(len(read_csv("derived-feature-operations.csv")) - 1),
        "N_METRICS": str(len(read_csv("metric-direction.csv")) - 1),
        "N_PLOTS": str(len({r["plot_type"] for r in read_csv("plot-type-compatibility.csv")})),
        "N_VARTYPES": str(len(read_csv("variable-option-compatibility.csv"))),
        "N_TABLES": str(len(list(MAT.glob("*.csv")))),
        "N_ADR": str(len(list((REPO / "specs" / "architecture" / "adr").glob("*.md")))),
        "N_SECTIONS": str(len(re.findall(r"^[a-z_]+:", ref, re.M))),
        "N_REFLINES": str(len(ref.splitlines())),
        "LOC_TOTAL": f"{total:,}",
    }
    # code-size chart (horizontal bars)
    f["LOC_CHART"] = barchart([(k, v) for k, v in loc.items()], "ternred", "lines of code")
    f["LIB_CHART"] = barchart(sorted(libs.items(), key=lambda kv: -kv[1]), "steel", "estimators", width=70)
    # error codes per area, stacked by severity
    order = sorted(by_area_sev, key=lambda a: -sum(by_area_sev[a].values()))
    f["ERR_CHART"] = stacked(order, by_area_sev)
    f["MODULE_ROWS"] = "\n".join(
        f"\\code{{{esc(m)}}} & {n:,} \\\\" for m, n in modules)
    f["AREA_LIST"] = ", ".join(f"\\code{{{a}}} ({area[a]})" for a in order)
    return f


def barchart(items, colour, unit, width=120) -> str:
    mx = max(v for _, v in items)
    rows = []
    bh, gapy = 5.0, 2.2
    for i, (k, v) in enumerate(items):
        y = -i * (bh + gapy)
        L = width * v / mx
        rows.append(
            f"\\node[anchor=east, font=\\small\\ttfamily\\color{{steel}}] at (-1.5mm,{y - bh / 2:.1f}mm) {{{k}}};"
            f"\\fill[{colour}, rounded corners=1pt] (0,{y:.1f}mm) rectangle ({L:.1f}mm,{y - bh:.1f}mm);"
            f"\\node[anchor=west, font=\\small\\color{{black}}] at ({L + 1.2:.1f}mm,{y - bh / 2:.1f}mm) {{{v:,}}};")
    ybot = -len(items) * (bh + gapy) + gapy
    rows.append(f"\\draw[terngray!60, line width=.4pt] (0,1mm) -- (0,{ybot - 1:.1f}mm);")
    return (r"\begin{center}\begin{tikzpicture}" + "\n".join(rows)
            + f"\\node[anchor=north west, font=\\scriptsize\\color{{terngray}}] at (0,{ybot - 1.5:.1f}mm) {{bar length = {unit}}};"
            + r"\end{tikzpicture}\end{center}")


def stacked(order, data) -> str:
    cols = [("error", "ternred"), ("warning", "ternorange"), ("info", "terngray")]
    mx = max(sum(c.values()) for c in data.values())
    width, bh, gapy = 110.0, 4.4, 1.8
    o = [r"\begin{center}\begin{tikzpicture}"]
    for i, a in enumerate(order):
        y = -i * (bh + gapy)
        x = 0.0
        o.append(f"\\node[anchor=east, font=\\small\\ttfamily\\color{{steel}}] at (-1.5mm,{y - bh / 2:.1f}mm) {{{a}}};")
        for s, col in cols:
            n = data[a][s]
            if not n:
                continue
            L = width * n / mx
            o.append(f"\\fill[{col}] ({x + 0.25:.2f}mm,{y:.1f}mm) rectangle ({x + L - 0.25:.2f}mm,{y - bh:.1f}mm);")
            if L > 4:
                o.append(f"\\node[font=\\scriptsize\\color{{white}}] at ({x + L / 2:.1f}mm,{y - bh / 2:.1f}mm) {{{n}}};")
            x += L
        o.append(f"\\node[anchor=west, font=\\small] at ({x + 1:.1f}mm,{y - bh / 2:.1f}mm) {{{sum(data[a].values())}}};")
    yb = -len(order) * (bh + gapy)
    lx = 0
    for s, col in cols:
        o.append(f"\\fill[{col}] ({lx}mm,{yb - 2:.1f}mm) rectangle ({lx + 4}mm,{yb - 5:.1f}mm);"
                 f"\\node[anchor=west, font=\\scriptsize] at ({lx + 5}mm,{yb - 3.5:.1f}mm) {{{s}}};")
        lx += 24
    o.append(r"\end{tikzpicture}\end{center}")
    return "\n".join(o)


# ----------------------------------------------------------------------- build
def main() -> None:
    logo_dir = Path(sys.argv[1])
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    shutil.copy(logo_dir / "full.png", OUT / "img" / "ternium-logo.png")
    shutil.copy(logo_dir / "rev.png", OUT / "img" / "ternium-logo-reverse.png")

    ref = (REPO / "tests" / "fixtures" / "valid" / "pipeline_config.yaml").read_text(encoding="utf-8")
    ref_body = "\n".join(l for l in ref.splitlines()[5:]).strip("\n")  # drop the 5-line file header
    hitl = (REPO / "tests" / "fixtures" / "valid" / "hitl_overrides.yaml").read_text(encoding="utf-8")
    hitl_body = "\n".join(l for l in hitl.splitlines() if not l.startswith("#"))

    subs = facts()
    subs.update({
        "T_ERRORS": tbl_errors(), "T_ESTIMATORS": tbl_estimators(), "T_EST_NOTES": tbl_estimator_notes(),
        "T_OPERATIONS": tbl_operations(), "T_VAROPTS": tbl_varopts(), "T_PLOTS": tbl_plots(),
        "T_SPLITCV": tbl_splitcv(), "T_METRICDIR": tbl_metric_direction(), "T_OOR": tbl_oor(),
        "YAML_FULL": yaml_block(ref_body, "pipeline_config.yaml — reference configuration (contract 2.6)", breakable=True),
        "YAML_HITL": yaml_block(hitl_body, "hitl_overrides.yaml — reference overrides file"),
    })
    sys.path.insert(0, str(HERE))
    import content  # noqa: E402  (phase snippets, flows and commands)
    subs.update(content.blocks(yaml_block, shell_block, code_block, flow))

    tex = "".join((HERE / f"part{i}.tex").read_text(encoding="utf-8") for i in (1, 2, 3, 4))
    missing = set()

    def rep(m: re.Match) -> str:
        k = m.group(1)
        if k not in subs:
            missing.add(k)
            return m.group(0)
        return subs[k]

    tex = re.sub(r"@@([A-Z0-9_]+)@@", rep, tex)
    if missing:
        sys.exit(f"unresolved placeholders: {sorted(missing)}")
    (OUT / "technical-report.tex").write_text(tex, encoding="utf-8", newline="\n")
    print("wrote", OUT / "technical-report.tex")
    if "--no-pdf" in sys.argv:
        return
    for _ in range(3):
        r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", "technical-report.tex"],
                           cwd=OUT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout[-4000:])
            sys.exit("lualatex failed")
    for ext in ("aux", "log", "out", "toc", "lof", "lot"):
        p = OUT / f"technical-report.{ext}"
        if p.exists() and ext != "log":
            p.unlink()
    print("wrote", OUT / "technical-report.pdf")


if __name__ == "__main__":
    main()
