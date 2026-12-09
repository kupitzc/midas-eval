"""Build publication-grade print PDFs for the DAIRA-20 Full Report and Executive Highlights Packet.

Converts the canonical Markdown files (`docs/POST_04_DAIRA20_ROBUSTNESS_AUDIT.md` and
`docs/DAIRA20_EXECUTIVE_HIGHLIGHTS.md`) into clean self-contained HTML with offline-safe
editorial typography and renders them via local Chrome/Edge headless into `docs/reports/`.
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
REPORTS_DIR = DOCS_DIR / "reports"

BROWSER_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)

# Clean offline Unicode/HTML rendering for inline & display LaTeX expressions in our two docs
MATH_DISPLAY_MAP: dict[str, str] = {
    r"\operatorname{logit}(p_i) = \operatorname{logit}(\hat{p}_{i,\text{GBDT}}^{\text{OOF}}) + \mu_{\text{res}} + \alpha_{g[i]}, \qquad \alpha_g \sim \mathcal{N}(0, \sigma_\alpha^2)": (
        'logit(<i>p<sub>i</sub></i>) &nbsp;=&nbsp; logit(<span class="math-hat">p</span><sub><i>i</i>,GBDT</sub><sup>OOF</sup>)'
        " &nbsp;+&nbsp; <i>&mu;</i><sub>res</sub> &nbsp;+&nbsp; <i>&alpha;</i><sub><i>g</i>[<i>i</i>]</sub>,"
        " &emsp;&emsp; <i>&alpha;<sub>g</sub></i> ~ Normal(0, <i>&sigma;</i><sub>&alpha;</sub><sup>2</sup>)"
    ),
    r"\operatorname{logit}(p_i) = \operatorname{logit}(\hat{p}_{i,\text{GBDT}}^{\text{OOF}}) + \mu_{\text{res}} + \alpha_{g[i]}": (
        'logit(<i>p<sub>i</sub></i>) &nbsp;=&nbsp; logit(<span class="math-hat">p</span><sub><i>i</i>,GBDT</sub><sup>OOF</sup>)'
        " &nbsp;+&nbsp; <i>&mu;</i><sub>res</sub> &nbsp;+&nbsp; <i>&alpha;</i><sub><i>g</i>[<i>i</i>]</sub>"
    ),
}


def _clean_inline_math(expr: str) -> str:
    """Convert short inline LaTeX math into crisp readable HTML typography (no raw TeX tokens)."""
    s = expr.strip()
    replacements = [
        (r"\Delta\text{lpd}", "&Delta;lpd"),
        (r"\text{lpd}_i", "lpd<sub><i>i</i></sub>"),
        (r"\hat{p}_{i,\text{GBDT}}", '<span class="math-hat">p</span><sub><i>i</i>,GBDT</sub>'),
        (r"\hat{\sigma}_\alpha", '<span class="math-hat">&sigma;</span><sub>&alpha;</sub>'),
        (r"\sigma_{\text{maker}}", "<i>&sigma;</i><sub>maker</sub>"),
        (r"\sigma_{\text{origin}}", "<i>&sigma;</i><sub>origin</sub>"),
        (r"\sigma_{\text{paper}}", "<i>&sigma;</i><sub>paper</sub>"),
        (r"\sigma_{\text{topic}}", "<i>&sigma;</i><sub>topic</sub>"),
        (r"\sigma_{\text{item}}", "<i>&sigma;</i><sub>item</sub>"),
        (r"\sigma_{\text{obs}}", "<i>&sigma;</i><sub>obs</sub>"),
        (r"\sigma_\alpha", "<i>&sigma;</i><sub>&alpha;</sub>"),
        (r"\sigma_b^2", "<i>&sigma;<sub>b</sub></i><sup>2</sup>"),
        (r"\sigma_b", "<i>&sigma;<sub>b</sub></i>"),
        (r"\kappa_J/\kappa_T", "<i>&kappa;<sub>J</sub></i>/<i>&kappa;<sub>T</sub></i>"),
        (r"\kappa_J / \kappa_T", "<i>&kappa;<sub>J</sub></i> / <i>&kappa;<sub>T</sub></i>"),
        (r"\kappa_J", "<i>&kappa;<sub>J</sub></i>"),
        (r"\kappa_T", "<i>&kappa;<sub>T</sub></i>"),
        (r"\theta_{a,k}", "<i>&theta;<sub>a,k</sub></i>"),
        (r"\theta_{b,k}", "<i>&theta;<sub>b,k</sub></i>"),
        (r"\rho", "<i>&rho;</i>"),
        (r"\gamma_{\text{NL}}", "<i>&gamma;</i><sub>NL</sub>"),
        (r"\mu_{g,i}", "<i>&mu;<sub>g,i</sub></i>"),
        (r"\mu_{\text{res}}", "<i>&mu;</i><sub>res</sub>"),
        (r"\alpha_g", "<i>&alpha;<sub>g</sub></i>"),
        (r"\bar{p}_i", '<span class="math-bar">p</span><sub><i>i</i></sub>'),
        (r"p_i^{(s)}", "<i>p<sub>i</sub></i><sup>(<i>s</i>)</sup>"),
        (r"p(y_i \mid \theta^{(s)})", "<i>p</i>(<i>y<sub>i</sub></i> | <i>&theta;</i><sup>(<i>s</i>)</sup>)"),
        (r"\frac{1}{S}\sum_s", "(1/<i>S</i>) &Sigma;<sub><i>s</i></sub>"),
        (r"\log", "log"),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\max \hat{R}", 'max <span class="math-hat">R</span>'),
        (r"\hat{R}", '<span class="math-hat">R</span>'),
        (r"\mathcal{N}(0, \sigma_b^2)", "Normal(0, <i>&sigma;<sub>b</sub></i><sup>2</sup>)"),
        (r"\mathcal{N}", "Normal"),
        (r"\in", "&isin;"),
        (r"\sim", "~"),
        (r"\to", "&rarr;"),
        (r"\le", "&le;"),
        (r"\ge", "&ge;"),
        (r"\times", "&times;"),
        (r"\mid", "|"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"10^{-10}", "10<sup>&minus;10</sup>"),
        (r"10^{-14}", "10<sup>&minus;14</sup>"),
        (r"t^*", "<i>t</i>*"),
        (r"b_g", "<i>b<sub>g</sub></i>"),
        (r"b_t", "<i>b<sub>t</sub></i>"),
        (r"L_0", "<i>L</i><sub>0</sub>"),
        (r"L_m", "<i>L<sub>m</sub></i>"),
        (r"P(<0)", "<i>P</i>(&lt;0)"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
    return f'<span class="math-inline">{s}</span>'


def _render_inline(text: str, *, base_dir: Path) -> str:
    """Render inline Markdown (code, math, images, links, bold, italic) safely to HTML."""
    tokens: list[str] = []

    def _stash(raw_html: str) -> str:
        idx = len(tokens)
        tokens.append(raw_html)
        return f"\x00TOK{idx}\x00"

    # 1. Inline code spans first so `$` or `*` inside code stay literal
    def _code_repl(m: re.Match[str]) -> str:
        return _stash(f"<code>{html.escape(m.group(1))}</code>")

    work = re.sub(r"`([^`]+)`", _code_repl, text)

    # 2. Inline math $...$
    def _math_repl(m: re.Match[str]) -> str:
        return _stash(_clean_inline_math(m.group(1)))

    work = re.sub(r"\$([^$\n]+)\$", _math_repl, work)

    # 3. Escape remaining HTML characters
    work = html.escape(work)

    # 4. Markdown links [label](url)
    def _link_repl(m: re.Match[str]) -> str:
        lbl = m.group(1)
        href = m.group(2)
        if href.startswith(("http://", "https://")):
            return f'<a href="{href}">{lbl}</a>'
        return f'<span class="doc-ref">{lbl}</span>'

    work = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link_repl, work)

    # 5. Bold + italic, bold (allowing nested italic), italic
    work = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", work)
    work = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", work)
    work = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", work)

    # 6. Restore stashed HTML tokens
    for idx, tok in enumerate(tokens):
        work = work.replace(f"\x00TOK{idx}\x00", tok)
    return work


def _md_to_html_body(md_text: str, *, base_dir: Path) -> str:
    """Minimal, deterministic Markdown-to-HTML converter supporting tables, figures, callouts, and code."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue

        # Display math block $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            expr = stripped[2:-2].strip()
            rendered = MATH_DISPLAY_MAP.get(expr, _clean_inline_math(expr))
            out.append(f'<div class="math-block">{rendered}</div>')
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            out.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Standalone image ![caption](path)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            caption = html.escape(img_m.group(1))
            rel_path = img_m.group(2)
            img_path = (base_dir / rel_path).resolve()
            img_uri = img_path.as_uri()
            out.append(
                f'<figure class="report-figure">'
                f'<img src="{img_uri}" alt="{caption}">'
                f"<figcaption>{caption}</figcaption>"
                f"</figure>"
            )
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            content = _render_inline(hm.group(2).strip(), base_dir=base_dir)
            out.append(f"<h{lvl}>{content}</h{lvl}>")
            i += 1
            continue

        # Blockquote (callout box)
        if stripped.startswith(">"):
            bq_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(lines[i].strip()[1:].strip())
                i += 1
            inner = "<br>".join(_render_inline(b, base_dir=base_dir) for b in bq_lines if b)
            out.append(f'<blockquote class="callout">{inner}</blockquote>')
            continue

        # Markdown pipe table
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            hdr_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_raw = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = [
                "right" if (a.endswith(":") and not a.startswith(":")) else ("center" if (a.startswith(":") and a.endswith(":")) else "left")
                for a in align_raw
            ]
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            thead = "".join(
                f'<th style="text-align:{aligns[j] if j < len(aligns) else "left"}">{_render_inline(c, base_dir=base_dir)}</th>'
                for j, c in enumerate(hdr_cells)
            )
            tbody_rows = []
            for r in rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[j] if j < len(aligns) else "left"}">{_render_inline(c, base_dir=base_dir)}</td>'
                    for j, c in enumerate(r)
                )
                tbody_rows.append(f"<tr>{tds}</tr>")
            out.append(f'<div class="table-wrap"><table><thead><tr>{thead}</tr></thead><tbody>{"".join(tbody_rows)}</tbody></table></div>')
            continue

        # Unordered or ordered list (supporting nested sub-bullets at any >=2-space indent)
        if re.match(r"^([-*]|\d+\.)\s+", stripped):
            is_ordered = bool(re.match(r"^\d+\.\s+", stripped))
            tag = "ol" if is_ordered else "ul"
            items: list[str] = []
            while i < n:
                raw_l = lines[i]
                st = raw_l.strip()
                if not st:
                    break
                sub_m = re.match(r"^(\s{2,})[-*]\s+(.+)$", raw_l)
                if sub_m:
                    indent_len = len(sub_m.group(1))
                    sub_txt = sub_m.group(2)
                    if items:
                        if indent_len >= 4:
                            items[-1] += f'<div class="sub-item-2">&#9702;&nbsp;{_render_inline(sub_txt, base_dir=base_dir)}</div>'
                        else:
                            items[-1] += f'<div class="sub-item">&bull;&nbsp;{_render_inline(sub_txt, base_dir=base_dir)}</div>'
                    i += 1
                    continue
                if is_ordered and re.match(r"^\d+\.\s+", st):
                    body_txt = re.sub(r"^\d+\.\s+", "", st)
                    items.append(_render_inline(body_txt, base_dir=base_dir))
                    i += 1
                    continue
                if (not is_ordered) and re.match(r"^[-*]\s+", st):
                    body_txt = re.sub(r"^[-*]\s+", "", st)
                    items.append(_render_inline(body_txt, base_dir=base_dir))
                    i += 1
                    continue
                break
            out.append(f"<{tag}>" + "".join(f"<li>{it}</li>" for it in items) + f"</{tag}>")
            continue

        # Regular paragraph (preserve trailing double-space hard linebreaks)
        para_parts: list[str] = []
        while i < n:
            cur = lines[i]
            cur_s = cur.strip()
            if (
                not cur_s
                or cur_s == "---"
                or cur_s.startswith(("#", ">", "```", "$$", "|", "!["))
                or re.match(r"^([-*]|\d+\.)\s+", cur_s)
            ):
                break
            hard_br = cur.endswith("  ")
            para_parts.append(_render_inline(cur_s, base_dir=base_dir) + ("<br>" if hard_br else " "))
            i += 1
        out.append(f"<p>{''.join(para_parts).strip()}</p>")

    return "\n".join(out)


def _wrap_html(body_html: str, *, title: str, compact: bool) -> str:
    page_margin = "0.48in 0.52in" if compact else "0.50in 0.52in"
    base_pt = "9.2pt" if compact else "9.1pt"
    h1_pt = "16.5pt" if compact else "17.5pt"
    h2_pt = "11.5pt" if compact else "12.2pt"
    h3_pt = "10.0pt" if compact else "10.3pt"
    table_pt = "7.4pt" if compact else "7.1pt"
    fig_max_h = "4.05in" if compact else "4.55in"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  @page {{
    size: letter;
    margin: {page_margin};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif;
    font-size: {base_pt};
    line-height: {"1.39" if compact else "1.44"};
    color: #1e293b;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  h1 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: {h1_pt};
    line-height: 1.20;
    color: #0f172a;
    margin: 0 0 8px 0;
    padding-bottom: 6px;
    border-bottom: 2.2px solid #0f5c6e;
  }}
  h2 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: {h2_pt};
    color: #0f5c6e;
    margin: {"12px 0 5px 0" if compact else "16px 0 6px 0"};
    padding-bottom: 2px;
    border-bottom: 1px solid #cbd5e1;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: {h3_pt};
    color: #0f172a;
    margin: {"9px 0 4px 0" if compact else "12px 0 4px 0"};
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: {"0 0 6px 0" if compact else "0 0 7px 0"};
  }}
  hr {{
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: {"7px 0" if compact else "10px 0"};
  }}
  ul, ol {{
    margin: {"3px 0 7px 0" if compact else "4px 0 8px 0"};
    padding-left: 18px;
  }}
  li {{
    margin-bottom: {"3.2px" if compact else "4px"};
  }}
  .sub-item {{
    margin: 2px 0 1px 10px;
    font-size: 95%;
    color: #334155;
  }}
  .sub-item-2 {{
    margin: 1.5px 0 1px 22px;
    font-size: 92%;
    color: #475569;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 86%;
    background: #f1f5f9;
    color: #0f172a;
    padding: 0.5px 3.5px;
    border-radius: 3px;
  }}
  pre {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 8px 10px;
    border-radius: 5px;
    font-size: 7.7pt;
    line-height: 1.38;
    overflow-x: hidden;
    white-space: pre-wrap;
    word-break: break-word;
    break-inside: avoid;
  }}
  pre code {{
    background: transparent;
    color: inherit;
    padding: 0;
  }}
  blockquote.callout {{
    margin: {"7px 0" if compact else "9px 0"};
    padding: {"7px 11px" if compact else "8px 12px"};
    background: #f0f7f8;
    border-left: 3.5px solid #0f5c6e;
    border-radius: 0 4px 4px 0;
    font-size: 94%;
    break-inside: avoid;
  }}
  .math-block {{
    text-align: center;
    margin: {"6px 0" if compact else "8px 0"};
    padding: {"6px 10px" if compact else "7px 12px"};
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 10.0pt;
    break-inside: avoid;
  }}
  .math-inline {{
    font-family: Georgia, "Times New Roman", serif;
  }}
  .math-hat, .math-bar {{
    position: relative;
    display: inline-block;
    font-style: italic;
    padding-right: 0.05em;
  }}
  .math-hat::before {{
    content: "\\02C6";
    position: absolute;
    top: -0.38em;
    left: 56%;
    transform: translateX(-50%);
    font-style: normal;
    font-size: 0.92em;
    line-height: 1;
  }}
  .math-bar::before {{
    content: "\\00AF";
    position: absolute;
    top: -0.32em;
    left: 54%;
    transform: translateX(-50%);
    font-style: normal;
    font-size: 0.88em;
    line-height: 1;
  }}
  a {{
    color: #0f5c6e;
    text-decoration: none;
  }}
  .doc-ref {{
    color: #0f5c6e;
    font-weight: 500;
  }}
  .table-wrap {{
    margin: {"6px 0 8px 0" if compact else "7px 0 10px 0"};
    break-inside: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: {table_pt};
    line-height: 1.30;
    table-layout: auto;
  }}
  thead {{
    display: table-header-group;
  }}
  tr {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: 600;
    padding: 4px 5px;
    border: 0.5px solid #334155;
    vertical-align: bottom;
  }}
  th code {{
    background: #334155;
    color: #f8fafc;
  }}
  td {{
    padding: 3.5px 5px;
    border: 0.5px solid #cbd5e1;
    vertical-align: top;
    word-wrap: break-word;
  }}
  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  figure.report-figure {{
    margin: {"7px 0 8px 0" if compact else "10px 0 12px 0"};
    padding: 5px;
    background: #faf9f6;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.report-figure img {{
    max-width: 100%;
    max-height: {fig_max_h};
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.report-figure figcaption {{
    margin-top: 4px;
    font-size: 7.6pt;
    color: #475569;
    font-style: italic;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""


def _find_browser() -> Path:
    for p in BROWSER_CANDIDATES:
        if p.exists():
            return p
    for name in ("chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise RuntimeError("Neither Google Chrome nor Microsoft Edge was found for headless PDF printing.")


def render_markdown_to_pdf(md_path: Path, pdf_out: Path, *, title: str, compact: bool) -> None:
    browser = _find_browser()
    md_text = md_path.read_text(encoding="utf-8")
    body = _md_to_html_body(md_text, base_dir=md_path.parent)
    html_doc = _wrap_html(body, title=title, compact=compact)
    pdf_out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / f"{md_path.stem}.html"
        html_path.write_text(html_doc, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_out.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not pdf_out.exists() or pdf_out.stat().st_size == 0:
            raise RuntimeError(f"Headless PDF render failed ({res.returncode}): {res.stderr}")
    print(f"Rendered {pdf_out} ({pdf_out.stat().st_size:,} B)")


def main() -> None:
    render_markdown_to_pdf(
        DOCS_DIR / "POST_04_DAIRA20_ROBUSTNESS_AUDIT.md",
        REPORTS_DIR / "DAIRA20_Full_Technical_Report.pdf",
        title="DAIRA-20 Full Technical Report & Separate v0.3 R&D — midas-eval",
        compact=False,
    )
    render_markdown_to_pdf(
        DOCS_DIR / "DAIRA20_EXECUTIVE_HIGHLIGHTS.md",
        REPORTS_DIR / "DAIRA20_Executive_Highlights_Packet.pdf",
        title="DAIRA-20 Executive Highlights Packet — midas-eval",
        compact=True,
    )


if __name__ == "__main__":
    main()
