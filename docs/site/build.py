#!/usr/bin/env python3
"""Build the Vietnamese static docs site from content.md to index.html."""
from __future__ import annotations

import argparse
import html
import re
import shutil
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>audio-whisper — Hướng dẫn sử dụng tiếng Việt</title>
<style>
body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; line-height: 1.65; color: #1f2933; background: #fafafa; }}
h1 {{ color: #0b5394; }} h2 {{ margin-top: 2rem; border-bottom: 1px solid #d9e2ec; padding-bottom: .3rem; }}
code, pre {{ background: #eef2f7; padding: .1rem .3rem; border-radius: 4px; }}
code {{ overflow-wrap:anywhere; white-space:pre-wrap; max-width:100%; }}
pre {{ padding: .8rem; overflow-x: auto; max-width:100%; }}
pre code {{ display: block; padding: 0; overflow-wrap:anywhere; white-space:pre-wrap; max-width:100%; }}
a {{ color: #0b5394; }}
img {{ max-width: 100%; height: auto; border: 1px solid #d9e2ec; border-radius: 6px; }}
figure {{ margin: 1rem 0; }}
figcaption {{ color: #52606d; font-size: .9rem; }}
.warn {{ background: #fff4e5; border-left: 4px solid #f0ad4e; padding: .8rem 1rem; }}
nav {{ background: #eef6ff; border: 1px solid #cfe2ff; border-radius: 8px; padding: .8rem 1rem; }}
nav a {{ text-decoration: none; }}
</style>
</head>
<body>
<nav><strong>Mục lục nhanh:</strong> {nav}</nav>
{body}
<footer><p><small>audio-whisper — tài liệu tiếng Việt cho người dùng không chuyên. Windows/GPU/Zoom/nhà cung cấp thật: NOT_LIVE_VERIFIED.</small></p></footer>
</body>
</html>
"""

_HEADING_ID_RE = re.compile(r"\s*\{#([A-Za-z0-9_-]+)\}\s*$")
_IMAGE_LINE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)$")
_INLINE_RE = re.compile(
    r"`([^`\n]+)`|\*\*([^*\n]+)\*\*|\[([^\]\n]+)\]\(([^)\s]+)\)"
)


def _slugify(text: str) -> str:
    folded = html.unescape(str(text)).translate(str.maketrans("đĐ", "dD"))
    decomposed = unicodedata.normalize("NFD", folded)
    without_marks = "".join(
        char for char in decomposed if unicodedata.category(char) != "Mn"
    )
    slug = re.sub(r"[^a-z0-9]+", "-", without_marks.lower()).strip("-")
    return slug or "section"


def _split_heading(text: str) -> tuple[str, str]:
    match = _HEADING_ID_RE.search(text)
    if match:
        title = text[: match.start()].strip()
        return title, match.group(1)
    title = text.strip()
    return title, _slugify(title)


def _safe_href(href: str) -> bool:
    decoded = html.unescape(href)
    if ":" not in decoded:
        return True  # relative link or #anchor
    return bool(re.match(r"^(?:https?|mailto):", decoded, re.IGNORECASE))


def render_inline(text: str) -> str:
    """HTML-escape first, then render inline Markdown (code/bold/links)."""
    escaped = html.escape(str(text))

    def replace(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            return f"<code>{match.group(1)}</code>"
        if match.group(2) is not None:
            return f"<strong>{match.group(2)}</strong>"
        label, href = match.group(3), match.group(4)
        if not _safe_href(href):
            return match.group(0)
        return f'<a href="{href}">{label}</a>'

    return _INLINE_RE.sub(replace, escaped)


def extract_headings(text: str) -> list[tuple[str, str]]:
    """Return ``(id, title)`` for every visible h2 heading in *text*."""
    headings: list[tuple[str, str]] = []
    in_code = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not line.startswith("## "):
            continue
        title, heading_id = _split_heading(line[3:].strip())
        headings.append((heading_id, title))
    return headings


def markdown_to_html(text: str) -> str:
    lines = text.splitlines()
    out: list[str] = []
    in_list = False
    in_code = False
    code_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip()
        if line.startswith("```"):
            if in_list:
                out.append("</ul>")
                in_list = False
            if in_code:
                out.append("<pre><code>" + html.escape("\n".join(code_lines)) + "</code></pre>")
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue
        if not line.strip():
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        image_match = _IMAGE_LINE_RE.match(line.strip())
        if image_match:
            if in_list:
                out.append("</ul>")
                in_list = False
            alt, src = image_match.group(1).strip(), image_match.group(2).strip()
            if not _safe_href(src):
                out.append(f"<p>{html.escape(line)}</p>")
                continue
            caption = f"<figcaption>{html.escape(alt)}</figcaption>" if alt else ""
            out.append(
                f'<figure><img src="{html.escape(src)}" alt="{html.escape(alt)}">'
                f"{caption}</figure>"
            )
            continue
        if line.startswith("# "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h1>{render_inline(line[2:].strip())}</h1>")
        elif line.startswith("## "):
            if in_list:
                out.append("</ul>")
                in_list = False
            title, heading_id = _split_heading(line[3:].strip())
            out.append(f'<h2 id="{html.escape(heading_id)}">{render_inline(title)}</h2>')
        elif line.startswith("### "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{render_inline(line[4:].strip())}</h3>")
        elif line.startswith("- ") or re.match(r"^\d+\. ", line):
            if not in_list:
                out.append("<ul>")
                in_list = True
            item = re.sub(r"^(- |\d+\. )", "", line).strip()
            out.append(f"<li>{render_inline(item)}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            css_class = (
                ' class="warn"'
                if "Cảnh báo quyền riêng tư" in line or "Lưu ý quan trọng" in line
                else ""
            )
            out.append(f"<p{css_class}>{render_inline(line)}</p>")
    if in_list:
        out.append("</ul>")
    if in_code:
        out.append("<pre><code>" + html.escape("\n".join(code_lines)) + "</code></pre>")
    return "\n".join(out)


def build(output: str | Path | None = None, *, source: str | Path | None = None) -> Path:
    source_path = Path(source) if source is not None else HERE / "content.md"
    target = Path(output) if output is not None else HERE / "index.html"
    source_text = source_path.read_text(encoding="utf-8")
    body = markdown_to_html(source_text)
    headings = extract_headings(source_text)
    nav = " · ".join(
        f'<a href="#{html.escape(heading_id)}">{html.escape(title)}</a>'
        for heading_id, title in headings
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(TEMPLATE.format(body=body, nav=nav), encoding="utf-8")
    # Copy the real screenshots next to a build made to another directory so
    # the <img src="img/..."> references always resolve.
    source_img = source_path.parent / "img"
    target_img = target.parent / "img"
    try:
        same = source_img.resolve() == target_img.resolve()
    except OSError:
        same = False
    if source_img.is_dir() and not same:
        shutil.copytree(source_img, target_img, dirs_exist_ok=True)
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(HERE / "index.html"))
    parser.add_argument("--source", default=str(HERE / "content.md"))
    args = parser.parse_args(argv)
    target = build(args.out, source=args.source)
    print(f"built {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
