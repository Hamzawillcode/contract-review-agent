"""Build a learning PDF from its Markdown source.

    Markdown --python-markdown + Pygments + latex2mathml--> HTML --headless Chrome--> PDF

  * ```mermaid blocks become diagrams (Mermaid, pinned version, rendered in Chrome)
  * $$ ... $$ (display) and \\( ... \\) (inline) LaTeX become MathML, which Chrome draws natively
  * code blocks are highlighted by Pygments at build time (no JavaScript needed)
  * a line `{{include path/to/file.md}}` (path relative to the project root) is replaced by
    that file's contents, so generated result tables are pasted in, never retyped
  * images are resolved relative to the Markdown file (SVG charts stay vector graphics)

Usage:
    uv run --group docs python scripts/build_docs.py docs/learning/02_Retriever_Development.md

Writes the PDF next to the Markdown file. Intermediate HTML goes to docs/build/ (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import re
import subprocess
import sys
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

import markdown
from latex2mathml.converter import convert as latex_to_mathml
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "docs" / "build"
MERMAID_VERSION = "11.17.2"
MERMAID_SHA256 = "581ed7d74bd9048d0e3a91363927d72ef22942d7722546b27f7cc29e35390eb8"
MERMAID_URL = f"https://cdn.jsdelivr.net/npm/mermaid@{MERMAID_VERSION}/dist/mermaid.min.js"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

FENCE = re.compile(r"^```(?P<lang>[\w-]*)[^\n]*\n(?P<body>.*?)^```[ \t]*$", re.S | re.M)
INLINE_CODE = re.compile(r"(`+)(?:(?!\1).)+?\1", re.S)
INCLUDE = re.compile(r"^\{\{include (?P<path>[^}]+)\}\}[ \t]*$", re.M)
IMG_SRC = re.compile(r'(<img [^>]*src=")(?P<src>[^"]+)(")')
DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$", re.S)
INLINE_MATH = re.compile(r"\\\((.+?)\\\)", re.S)

CSS = """
@page {
  size: A4; margin: 18mm 15mm 18mm 15mm;
  @bottom-left { content: "__FOOTER__"; font: 7.5pt -apple-system, Helvetica, sans-serif; color: #777; }
  @bottom-right { content: counter(page) " / " counter(pages); font: 7.5pt -apple-system, Helvetica, sans-serif; color: #777; }
}
@page :first { @bottom-left { content: none; } @bottom-right { content: none; } }
html { font: 10pt/1.45 -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; color: #1d1d1f; }
body { margin: 0; }
h1 { font-size: 22pt; margin: 0 0 6pt; color: #0b3d62; }
h2 { font-size: 15pt; color: #0b3d62; border-bottom: 1.5pt solid #0b3d62; padding-bottom: 2pt; margin-top: 18pt; break-before: page; break-after: avoid; }
h2.nobreak { break-before: auto; }
h3 { font-size: 12pt; color: #14507a; margin-top: 12pt; break-after: avoid; }
h4 { font-size: 10.5pt; color: #333; margin: 9pt 0 3pt; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
a { color: #14507a; text-decoration: none; }
code { font: 8.6pt/1.35 Menlo, "SF Mono", Consolas, monospace; background: #f3f5f7; padding: 0 2pt; border-radius: 2pt; }
.codehilite { background: #f6f8fa; border: 0.6pt solid #d8dee4; border-left: 2.5pt solid #14507a; border-radius: 3pt; padding: 5pt 7pt; margin: 6pt 0 9pt; break-inside: avoid; }
.codehilite pre { margin: 0; white-space: pre-wrap; word-break: break-word; font: 8.2pt/1.38 Menlo, "SF Mono", Consolas, monospace; }
.codehilite code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 8.8pt; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #e8eef4; color: #0b3d62; text-align: left; }
th, td { border: 0.6pt solid #c9d3dd; padding: 3pt 5pt; vertical-align: top; }
td code, th code { font-size: 8pt; }
blockquote { margin: 8pt 0; padding: 5pt 9pt; background: #fff8e6; border-left: 3pt solid #e0a100; break-inside: avoid; }
blockquote p { margin: 2pt 0; }
.math.display { text-align: center; margin: 8pt 0; font-size: 11.5pt; }
math { font-size: 1.08em; }
pre.mermaid { text-align: center; background: none; border: none; margin: 8pt 0 12pt; break-inside: avoid; font-size: 9pt; }
pre.mermaid svg { max-width: 100%; height: auto; max-height: 235mm; }
p img { display: block; max-width: 100%; max-height: 225mm; margin: 6pt auto 2pt; break-inside: avoid; }
p.caption, .caption { font-size: 8.5pt; color: #555; text-align: center; margin: 0 0 10pt; }
td small, th small { color: #666; font-size: 7.4pt; white-space: nowrap; }
.title-page { height: 250mm; display: flex; flex-direction: column; justify-content: center; }
.title-page .subtitle { font-size: 13pt; color: #444; margin-bottom: 18pt; }
.title-page table { width: auto; font-size: 9.5pt; }
.title-page thead { display: none; }
.toc ul { list-style: none; padding-left: 12pt; margin: 2pt 0; }
.toc > ul { padding-left: 0; }
.toc li { margin: 1pt 0; }
hr { border: none; border-top: 0.6pt solid #ccc; margin: 10pt 0; }
"""


def ensure_mermaid() -> Path:
    target = BUILD / "vendor" / f"mermaid-{MERMAID_VERSION}.min.js"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {MERMAID_URL}")
        with urllib.request.urlopen(MERMAID_URL, timeout=120) as response:
            target.write_bytes(response.read())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != MERMAID_SHA256:
        target.unlink()
        raise SystemExit(f"mermaid checksum mismatch ({digest}); deleted the file, re-run to download again")
    return target


def _convert_math(text: str) -> str:
    def display(match: re.Match) -> str:
        return f'\n<div class="math display">{latex_to_mathml(match.group(1).strip(), display="block")}</div>\n'

    def inline(match: re.Match) -> str:
        return latex_to_mathml(match.group(1).strip())

    # Math is only converted OUTSIDE inline code spans.
    parts, last = [], 0
    for code in INLINE_CODE.finditer(text):
        parts.append(INLINE_MATH.sub(inline, DISPLAY_MATH.sub(display, text[last : code.start()])))
        parts.append(code.group(0))
        last = code.end()
    parts.append(INLINE_MATH.sub(inline, DISPLAY_MATH.sub(display, text[last:])))
    return "".join(parts)


def preprocess(source: str) -> str:
    """Turn mermaid fences into <pre class="mermaid"> and LaTeX into MathML, leaving other code untouched."""
    out, last = [], 0
    for fence in FENCE.finditer(source):
        out.append(_convert_math(source[last : fence.start()]))
        if fence.group("lang") == "mermaid":
            out.append(f'\n<pre class="mermaid">\n{html.escape(fence.group("body"))}</pre>\n')
        else:
            out.append(fence.group(0))
        last = fence.end()
    out.append(_convert_math(source[last:]))
    return "".join(out)


def expand_includes(source: str) -> str:
    def include(match: re.Match) -> str:
        path = ROOT / match.group("path").strip()
        if not path.exists():
            raise SystemExit(f"include not found: {path}")
        return path.read_text(encoding="utf-8").rstrip("\n")

    return INCLUDE.sub(include, source)


def absolute_images(body: str, base: Path) -> str:
    def fix(match: re.Match) -> str:
        src = match.group("src")
        if re.match(r"^(?:[a-z]+:|/)", src):
            return match.group(0)
        path = (base / src).resolve()
        if not path.exists():
            raise SystemExit(f"image not found: {path}")
        return f"{match.group(1)}{path.as_uri()}{match.group(3)}"

    return IMG_SRC.sub(fix, body)


def render_html(md_path: Path, mermaid_js: Path) -> str:
    source = expand_includes(md_path.read_text(encoding="utf-8"))
    converter = markdown.Markdown(
        extensions=["extra", "codehilite", "toc", "sane_lists"],
        extension_configs={
            "codehilite": {"css_class": "codehilite", "guess_lang": False},
            "toc": {"toc_depth": "2-3", "title": "Contents"},
        },
    )
    body = absolute_images(converter.convert(preprocess(source)), md_path.parent)
    title_match = re.search(r"^# (.+)$", source, re.M)
    title = title_match.group(1) if title_match else md_path.stem
    pygments_css = HtmlFormatter(style="friendly").get_style_defs(".codehilite")
    footer = "Contract Review Agent · " + re.sub(r"[\\\"<>]", "", title)
    mermaid_src = mermaid_js.relative_to(BUILD).as_posix()
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{CSS.replace("__FOOTER__", footer)}{pygments_css}</style>
<script src="{mermaid_src}"></script>
<script>
  mermaid.initialize({{ startOnLoad: false, theme: "neutral", securityLevel: "strict",
                        flowchart: {{ htmlLabels: false, curve: "basis" }}, sequence: {{ mirrorActors: false, width: 110, actorMargin: 24, messageFontSize: 15, actorFontSize: 14 }} }});
  window.addEventListener("DOMContentLoaded", async () => {{
    await mermaid.run({{ querySelector: "pre.mermaid" }});
    document.body.dataset.mermaid = "done";
  }});
</script>
</head><body>
{body}
</body></html>"""


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    if not CHROME.exists():
        raise SystemExit(f"Google Chrome not found at {CHROME}")
    with tempfile.TemporaryDirectory(prefix="cra-chrome-") as profile:  # never touch the user's Chrome profile
        command = [
            str(CHROME), "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
            f"--user-data-dir={profile}", "--no-pdf-header-footer", "--virtual-time-budget=45000",
            "--run-all-compositor-stages-before-draw", f"--print-to-pdf={pdf_path}", html_path.as_uri(),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    if result.returncode != 0 or not pdf_path.exists():
        raise SystemExit(f"Chrome failed ({result.returncode}): {result.stderr[-2000:]}")


def verify(pdf_path: Path, md_path: Path) -> None:
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    # Chrome prints "fl"/"fi" as single ligature characters (e.g. U+FB02); NFKC maps them back.
    text = unicodedata.normalize("NFKC", text)
    # Raw diagram or formula source means it was not rendered; "Syntax error in text" is the
    # picture Mermaid draws in place of a diagram it cannot parse.
    leftovers = [s for s in ("flowchart ", "sequenceDiagram", "$$", "\\frac", "Syntax error in text") if s in text]
    headings = re.findall(r"^## (.+)$", md_path.read_text(encoding="utf-8"), re.M)
    missing = [h for h in headings if h.split(". ", 1)[-1][:25] not in text.replace("\n", " ")]
    print(f"PDF: {pdf_path.relative_to(ROOT)} | {len(reader.pages)} pages | {pdf_path.stat().st_size / 1e6:.2f} MB")
    print(f"unrendered markers: {leftovers or 'none'} | sections missing from PDF text: {missing or 'none'}")
    if leftovers:
        raise SystemExit("some diagrams or formulas were not rendered")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("markdown_file", type=Path)
    args = parser.parse_args()
    md_path = args.markdown_file.resolve()
    BUILD.mkdir(parents=True, exist_ok=True)
    mermaid_js = ensure_mermaid()
    html_path = BUILD / f"{md_path.stem}.html"
    html_path.write_text(render_html(md_path, mermaid_js), encoding="utf-8")
    pdf_path = md_path.with_suffix(".pdf")
    print_pdf(html_path, pdf_path)
    verify(pdf_path, md_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
