"""Render the English report and code documentation to PDF.

The Markdown sources are converted to styled HTML, printed to PDF with a local
Chromium-based browser through Playwright, and decorated with a professional
running header/footer by PyMuPDF. No network access is needed after packages
and a local Chrome/Edge browser are installed.

Usage:
    python scripts/build_documents.py
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import markdown
import pymupdf as fitz
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

COMMON_CSS = r"""
:root { --navy:#102A43; --teal:#0F766E; --gold:#C27803; --slate:#475569; --line:#D8E0E8; --wash:#F4F7FA; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Cambria", "Charter", "Georgia", serif; font-size: 10.55pt; line-height: 1.47; color: #17212B; margin: 0; }
h1, h2, h3, h4 { font-family: "Segoe UI", "Arial", sans-serif; color: var(--navy); line-height: 1.22; }
img { max-width: 100%; height: auto; }
h2 { font-size: 18.5pt; margin: 0 0 9pt; padding-bottom: 5pt; border-bottom: 2.2px solid var(--teal); page-break-after: avoid; break-after: avoid; }
h3 { font-size: 12.6pt; margin: 14pt 0 5pt; color: #163B57; page-break-after: avoid; break-after: avoid; }
h4 { font-size: 10.8pt; margin: 11pt 0 4pt; color: var(--teal); page-break-after: avoid; break-after: avoid; }
p { margin: 0 0 7.4pt; text-align: justify; hyphens: auto; orphans: 2; widows: 2; }
strong { color: #102A43; }
a { color: #0B5F73; text-decoration: none; }
ul, ol { margin: 0 0 8pt 19pt; padding: 0; }
li { margin-bottom: 3.4pt; }
.page-break { page-break-before: always; break-before: page; }
.lead { font-size: 11.4pt; line-height: 1.55; color: #263445; }
.muted { color: var(--slate); }
.small { font-size: 8.8pt; }
.center { text-align: center; }
.callout { background: #EEF7F5; border-left: 4px solid var(--teal); padding: 10pt 13pt 8pt; margin: 11pt 0 12pt; page-break-inside: avoid; }
.callout h4 { margin-top: 0; color: #0B5F5A; }
.callout p:last-child { margin-bottom: 0; }
.note { background: #F7F9FB; border: 1px solid var(--line); padding: 8pt 11pt; font-size: 9.4pt; margin: 9pt 0 11pt; page-break-inside: avoid; }
.eq { font-family: "Cambria Math", "Cambria", serif; text-align: center; font-size: 11pt; margin: 6pt 0 9pt; }
table { width: 100%; border-collapse: collapse; font-family: "Segoe UI", "Arial", sans-serif; font-size: 8.4pt; line-height: 1.32; margin: 6pt 0 12pt; page-break-inside: avoid; }
thead th { background: #173B57; color: white; font-weight: 600; text-align: left; padding: 5.2pt 6pt; border: 0.6px solid #173B57; }
tbody td { padding: 4.3pt 6pt; border-bottom: 0.6px solid #D4DCE4; vertical-align: top; }
tbody tr:nth-child(even) { background: #F4F7FA; }
td.num, th.num { text-align: right; white-space: nowrap; }
td.c, th.c { text-align: center; }
.table-caption { font-family: "Segoe UI", "Arial", sans-serif; font-size: 8.5pt; color: #334155; margin: -6pt 0 12pt; line-height: 1.35; page-break-after: avoid; break-after: avoid; }
figure { margin: 10pt 0 12pt; text-align: center; page-break-inside: avoid; }
figure img { width: 100%; max-width: 100%; height: auto; object-fit: contain; display: block; margin: 0 auto; }
figcaption { font-family: "Segoe UI", "Arial", sans-serif; font-size: 8.45pt; line-height: 1.38; text-align: left; color: #334155; margin-top: 4pt; }
code { font-family: "Cascadia Mono", "Consolas", monospace; font-size: 0.88em; background: #F1F5F9; padding: 1px 3px; border-radius: 2px; }
pre { font-family: "Cascadia Mono", "Consolas", monospace; font-size: 8.5pt; line-height: 1.42; background: #F4F7FA; border: 1px solid var(--line); border-left: 3px solid var(--teal); padding: 9pt 11pt; white-space: pre-wrap; page-break-inside: avoid; margin: 8pt 0 12pt; color: #17212B; }
pre code { background: transparent; padding: 0; font-size: inherit; }
.abstract { background: #F7F9FB; border-top: 3px solid var(--teal); border-bottom: 1px solid var(--line); padding: 13pt 17pt 10pt; margin: 2pt 0 14pt; }
.abstract h2 { border-bottom: none; margin-bottom: 3pt; padding-bottom: 0; font-size: 15pt; }
.abstract p { font-size: 10.2pt; }
.keywords { font-family: "Segoe UI", "Arial", sans-serif; font-size: 9pt; margin-top: 8pt; color: #334155; }
.toc { columns: 2; column-gap: 28pt; font-family: "Segoe UI", "Arial", sans-serif; font-size: 9.45pt; line-height: 1.45; margin: 7pt 0 0; }
.toc div { display: flex; justify-content: space-between; gap: 8pt; border-bottom: 0.5px dotted #AAB7C4; padding: 3pt 0; }
.toc .sub { padding-left: 12pt; color: #475569; font-size: 9.05pt; }
.toc .pg { color: #0F766E; font-weight: 600; }
.refs { font-family: "Segoe UI", "Arial", sans-serif; font-size: 9.1pt; line-height: 1.46; }
.refs li { margin-bottom: 5.5pt; }
.check { color: #0F766E; font-weight: 700; }
.badge { display: inline-block; padding: 2pt 7pt; border-radius: 10pt; font-family: "Segoe UI", sans-serif; font-size: 8pt; font-weight: 600; color: white; background: var(--teal); }
"""

REPORT_CSS = COMMON_CSS + r"""
@page { size: A4; margin: 22mm 19mm 21mm 19mm; }
@page:first { margin: 0; }
.cover { width: 210mm; height: 297mm; position: relative; overflow: hidden; background: #FCFDFE; page-break-after: always; color: #17212B; }
.cover .band { position: absolute; left: 0; top: 0; width: 100%; height: 43mm; background: #102A43; }
.cover .band:after { content: ""; position: absolute; left: 0; bottom: 0; width: 100%; height: 2.1mm; background: #0F9D8A; }
.cover .kicker { position: absolute; left: 24mm; top: 17mm; color: #A8DED8; font-family: "Segoe UI", sans-serif; font-size: 9.1pt; font-weight: 600; letter-spacing: 1.4px; }
.cover .course { position: absolute; left: 24mm; top: 52mm; font-family: "Segoe UI", sans-serif; font-size: 10pt; color: #0F766E; font-weight: 700; letter-spacing: .65px; text-transform: uppercase; }
.cover h1.title { position: absolute; left: 24mm; top: 67mm; width: 159mm; margin: 0; padding: 0; border: none; font-family: "Segoe UI", sans-serif; font-size: 31pt; font-weight: 700; line-height: 1.115; letter-spacing: -0.5px; color: #102A43; }
.cover .subtitle { position: absolute; left: 24mm; top: 135mm; width: 151mm; font-family: "Cambria", "Georgia", serif; font-size: 14pt; line-height: 1.38; color: #41576D; }
.cover .rule { position: absolute; left: 24mm; top: 158mm; width: 35mm; height: 1.5mm; background: #C27803; }
.cover .doctype { position: absolute; left: 24mm; top: 168mm; font-family: "Segoe UI", sans-serif; font-size: 9pt; font-weight: 700; letter-spacing: 1.2px; color: #C27803; }
.cover .meta { position: absolute; left: 24mm; top: 187mm; width: 151mm; border-collapse: collapse; font-family: "Segoe UI", sans-serif; font-size: 9.2pt; }
.cover .meta td { border: none; padding: 5.2pt 0; vertical-align: baseline; }
.cover .meta td.k { width: 34mm; color: #6B7C8F; font-size: 8.1pt; text-transform: uppercase; letter-spacing: .55px; font-weight: 600; }
.cover .meta td.v { color: #102A43; font-weight: 600; font-size: 10.1pt; }
.cover .foot { position: absolute; left: 24mm; bottom: 17mm; width: 162mm; border-top: 1px solid #D5DEE7; padding-top: 5mm; font-family: "Segoe UI", sans-serif; font-size: 8pt; color: #6B7C8F; display: flex; justify-content: space-between; }
.abstract-page h2 { margin-top: 0; }
.toc-title { font-family: "Segoe UI", sans-serif; color: #102A43; font-size: 14pt; font-weight: 700; margin: 14pt 0 4pt; padding-top: 9pt; border-top: 1px solid #D8E0E8; }
.kv { font-family: "Segoe UI", sans-serif; font-size: 9pt; }
.heat { color: #0F766E; font-weight: 700; }
"""

README_CSS = COMMON_CSS + r"""
@page { size: A4; margin: 20mm 18mm 20mm 18mm; }
@page:first { margin: 0; }
.doccover { width: 210mm; height: 297mm; position: relative; background: #FCFDFE; page-break-after: always; overflow: hidden; }
.doccover .sidebar { position: absolute; top: 0; left: 0; width: 15mm; height: 297mm; background: #0F766E; }
.doccover .inner { position: absolute; left: 29mm; top: 25mm; width: 157mm; }
.doccover .eyebrow { color: #0F766E; font-family: "Segoe UI", sans-serif; font-size: 9pt; font-weight: 700; letter-spacing: 1.15px; }
.doccover h1 { font-family: "Segoe UI", sans-serif; font-size: 36pt; line-height: 1.07; margin: 14mm 0 5mm; color: #102A43; }
.doccover .tag { font-family: "Cambria", serif; font-size: 15pt; color: #41576D; line-height: 1.4; }
.doccover .accent { width: 33mm; height: 1.5mm; background: #C27803; margin: 11mm 0 7mm; }
.doccover .info { font-family: "Segoe UI", sans-serif; font-size: 9.7pt; color: #334155; line-height: 1.8; }
.doccover .info b { color: #102A43; }
.doccover .foot { position: absolute; left: 29mm; bottom: 22mm; width: 155mm; border-top: 1px solid #D5DEE7; padding-top: 4mm; font-family: "Segoe UI", sans-serif; color: #6B7C8F; font-size: 8.2pt; }
body.doc { font-size: 9.95pt; line-height: 1.47; }
body.doc h1 { font-family: "Segoe UI", sans-serif; color: #102A43; font-size: 21pt; line-height: 1.15; margin: 0 0 8pt; border-bottom: 2.2px solid #0F766E; padding-bottom: 7pt; }
body.doc h2 { font-size: 15pt; margin-top: 14pt; }
body.doc h3 { font-size: 11.3pt; margin-top: 11pt; }
body.doc table { font-size: 8pt; }
body.doc pre { font-size: 8.05pt; line-height: 1.38; }
body.doc ul li { margin-bottom: 2.5pt; }
body.doc hr { border: none; border-top: 1px solid #D8E0E8; margin: 12pt 0; }
"""


def _embed_images(rendered_html: str, base_dir: Path) -> str:
    """Inline local images as data URIs so Chromium can load them via set_content."""

    import base64
    import mimetypes

    def repl(match: re.Match[str]) -> str:
        src = html.unescape(match.group(1))
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        p = (base_dir / src).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Missing image referenced by document: {src} -> {p}")
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        encoded = base64.b64encode(p.read_bytes()).decode("ascii")
        return f'src="data:{mime};base64,{encoded}"'

    return re.sub(r'src="([^"]+)"', repl, rendered_html)


def markdown_to_html(md_text: str, css: str, base_dir: Path, title: str) -> str:
    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "md_in_html", "attr_list"],
        output_format="html5",
    )
    body = _embed_images(body, base_dir)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>{css}</style></head>"
        f"<body>{body}</body></html>"
    )


def print_to_pdf(html_text: str, output_path: Path, *, browser_path: str | None = None) -> None:
    """Render an HTML string to PDF using an installed Chrome/Chromium/Edge."""

    candidates = [
        browser_path,
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    browser_path = next((p for p in candidates if p and Path(p).exists()), None)
    if browser_path is None:
        raise FileNotFoundError("No local Chrome/Chromium/Edge browser was found; pass --browser.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = output_path.with_suffix(".render.html")
    tmp_html.write_text(html_text, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=browser_path, headless=True, args=["--no-sandbox"])
        page = browser.new_page()
        page.goto(tmp_html.resolve().as_uri(), wait_until="load")
        page.emulate_media(media="print")
        page.wait_for_timeout(350)
        page.pdf(path=str(output_path), format="A4", print_background=True, prefer_css_page_size=True)
        browser.close()
    tmp_html.unlink(missing_ok=True)


def merge_pdfs(parts: list[Path], output_path: Path) -> None:
    """Concatenate rendered PDF parts, then remove the temporary parts."""

    merged = fitz.open()
    for part in parts:
        source = fitz.open(part)
        merged.insert_pdf(source)
        source.close()
    merged.save(output_path, garbage=3, deflate=True)
    merged.close()
    for part in parts:
        part.unlink(missing_ok=True)


def decorate_pdf(
    raw_pdf: Path,
    final_pdf: Path,
    *,
    title: str,
    subject: str,
    short_header: str,
    footer_label: str,
) -> None:
    """Add running header/footer, metadata, and PDF bookmarks after Chromium print."""

    doc = fitz.open(raw_pdf)
    n_pages = len(doc)
    navy = (0.063, 0.165, 0.263)
    slate = (0.29, 0.33, 0.38)
    teal = (0.059, 0.463, 0.431)
    for i, page in enumerate(doc):
        if i == 0:
            continue
        w, h = page.rect.width, page.rect.height
        # Header
        page.insert_text((53.5, 34.5), short_header, fontname="helv", fontsize=7.45, color=slate)
        right = "Biomedical Signal Processing  ·  Fall 2026"
        tw = fitz.get_text_length(right, fontname="helv", fontsize=7.45)
        page.insert_text((w - 53.5 - tw, 34.5), right, fontname="helv", fontsize=7.45, color=slate)
        page.draw_line(fitz.Point(53.5, 40.5), fitz.Point(w - 53.5, 40.5), color=(0.84, 0.87, 0.90), width=0.5)
        # Footer
        page.draw_line(fitz.Point(53.5, h - 39.0), fitz.Point(w - 53.5, h - 39.0), color=(0.84, 0.87, 0.90), width=0.5)
        page.insert_text((53.5, h - 27.0), "Course Project Author  ·  Public release  ·  " + footer_label, fontname="helv", fontsize=7.25, color=slate)
        page_text = f"Page {i + 1} of {n_pages}"
        tw = fitz.get_text_length(page_text, fontname="helv", fontsize=7.45)
        page.insert_text((w - 53.5 - tw, h - 27.0), page_text, fontname="helv", fontsize=7.45, color=teal)
    doc.set_metadata(
        {
            "title": title,
            "author": "Anonymous course project author",
            "subject": subject,
            "keywords": "biomedical signal processing, ECG, MIT-BIH, arrhythmia, subject-disjoint, reproducible research",
            "creator": "BMSP 2026 · HTML/Chromium/PyMuPDF",
        }
    )
    doc.save(final_pdf, garbage=3, deflate=True)
    doc.close()
    raw_pdf.unlink(missing_ok=True)


def build_report(browser_path: str | None = None) -> Path:
    md = (DOCS / "course_design_report.md").read_text(encoding="utf-8")
    cover_match = re.match(r"\s*(<section class=\"cover\">.*?</section>)\s*", md, re.S)
    if not cover_match:
        raise ValueError("The report Markdown must start with a <section class=\"cover\"> block.")
    cover_html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><style>"
        + REPORT_CSS
        + "@page { size: A4; margin: 0; } @page:first { margin: 0; } body { margin: 0; }</style></head><body>"
        + cover_match.group(1)
        + "</body></html>"
    )
    body_css = REPORT_CSS.replace("@page:first { margin: 0; }\n", "")
    html_text = markdown_to_html(
        md[cover_match.end():], body_css, DOCS, "Interpretable Single-Lead ECG Arrhythmia Classification"
    )
    raw = DOCS / "_report_raw.pdf"
    final = ROOT / "Course_Design_Report.pdf"
    cover_pdf = DOCS / "_report_cover.pdf"
    body_pdf = DOCS / "_report_body.pdf"
    print_to_pdf(cover_html, cover_pdf, browser_path=browser_path)
    print_to_pdf(html_text, body_pdf, browser_path=browser_path)
    merge_pdfs([cover_pdf, body_pdf], raw)
    decorate_pdf(
        raw,
        final,
        title="Interpretable Single-Lead ECG Arrhythmia Classification: A Subject-Disjoint Benchmark on MIT-BIH",
        subject="Biomedical Signal Processing Fall 2026 Course Design Report",
        short_header="Course Design Report  ·  Interpretable single-lead ECG arrhythmia classification",
        footer_label="Course Design Report",
    )
    return final


def build_readme_pdf(browser_path: str | None = None) -> Path:
    md = (ROOT / "README.md").read_text(encoding="utf-8")
    # README begins with the document cover as raw HTML followed by Markdown.
    cover_match = re.match(r"\s*(<section class=\"doccover\">.*?</section>)\s*", md, re.S)
    if not cover_match:
        raise ValueError("README must start with a <section class=\"doccover\"> block.")
    cover_html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><style>"
        + README_CSS
        + "@page { size: A4; margin: 0; } body { margin: 0; }</style></head><body>"
        + cover_match.group(1)
        + "</body></html>"
    )
    body_css = README_CSS.replace("@page:first { margin: 0; }\n", "")
    html_text = markdown_to_html(md[cover_match.end():], body_css, ROOT, "Code Documentation and README")
    html_text = html_text.replace("<body>", "<body class='doc'>", 1)
    raw = DOCS / "_readme_raw.pdf"
    final = ROOT / "Code_Documentation_README.pdf"
    cover_pdf = DOCS / "_readme_cover.pdf"
    body_pdf = DOCS / "_readme_body.pdf"
    print_to_pdf(cover_html, cover_pdf, browser_path=browser_path)
    print_to_pdf(html_text, body_pdf, browser_path=browser_path)
    merge_pdfs([cover_pdf, body_pdf], raw)
    decorate_pdf(
        raw,
        final,
        title="Code Documentation and README — Interpretable Single-Lead ECG Arrhythmia Classification",
        subject="Biomedical Signal Processing Fall 2026 Code Documentation and README",
        short_header="Code Documentation & README  ·  Reproducible single-lead ECG pipeline",
        footer_label="Code Documentation / README",
    )
    return final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", default=None, help="Path to chrome.exe/msedge/chromium")
    parser.add_argument("--only", choices=["report", "readme"], default=None)
    args = parser.parse_args()
    if args.only != "readme":
        print("Built", build_report(args.browser))
    if args.only != "report":
        print("Built", build_readme_pdf(args.browser))


if __name__ == "__main__":
    main()
