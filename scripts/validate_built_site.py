#!/usr/bin/env python3
"""Validate properties that are visible only after VitePress renders the book."""

from __future__ import annotations

import hashlib
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / ".vitepress" / "dist"
ARTICLE_RE = re.compile(r"^(?:ja/)?[0-9][0-9]-[^/]+/[^/]+\.md$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE_RE = re.compile(r"`+[^`\n]*`+")
DISPLAY_MATH_RE = re.compile(r"(?<!\\)\$\$")
INLINE_MATH_RE = re.compile(r"(?<![$\\])\$[^$\n]+?(?<!\\)\$(?!\$)")
TEXT_OUTPUT_SUFFIXES = {".css", ".html", ".js", ".json", ".xml"}
FORBIDDEN_RENDERED_REFERENCES = (
    "logo.svg",
    "design.babushkai.com/logo",
)


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []
        self.ids: list[str] = []
        self.diagrams: list[str] = []
        self.math_errors = 0
        self.math_containers = 0

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        values = dict(attrs)
        element_id = values.get("id")
        if element_id:
            self.ids.append(element_id)

        if tag == "a" and values.get("href"):
            self.hrefs.append(values["href"] or "")

        if tag == "img" and (values.get("src") or "").startswith("/diagrams/"):
            self.diagrams.append(values["src"])

        classes = set((values.get("class") or "").split())
        if tag == "mjx-container" and "MathJax" in classes:
            self.math_containers += 1
        if tag == "mjx-merror" or "mjx-merror" in classes:
            self.math_errors += 1


def strip_fenced_and_inline_code(text: str) -> str:
    lines: list[str] = []
    fence = ""
    for line in text.splitlines():
        match = FENCE_RE.match(line)
        if match:
            marker = match.group(1)
            if not fence:
                fence = marker
            elif marker == fence:
                fence = ""
            lines.append("")
        else:
            lines.append("" if fence else INLINE_CODE_RE.sub("", line))
    return "\n".join(lines)


def source_has_math(path: Path) -> bool:
    prose = strip_fenced_and_inline_code(path.read_text(encoding="utf-8"))
    return bool(DISPLAY_MATH_RE.search(prose) or INLINE_MATH_RE.search(prose))


def output_for_source(path: Path) -> Path:
    relative = path.relative_to(ROOT).with_suffix(".html")
    return DIST / relative


def resolve_html_target(source: Path, raw_href: str) -> tuple[Path, str] | None:
    parsed = urlsplit(raw_href)
    if parsed.scheme or parsed.netloc:
        return None

    path = unquote(parsed.path)
    fragment = unquote(parsed.fragment)
    if not path:
        return source, fragment

    # Only page links have heading fragments worth validating. Downloads, feeds,
    # and static assets are owned by their publishing steps.
    suffix = PurePosixPath(path).suffix
    if suffix and suffix not in {".html"}:
        return None

    if path.startswith("/"):
        relative = PurePosixPath(path.lstrip("/"))
    else:
        source_dir = PurePosixPath(source.relative_to(DIST).parent.as_posix())
        relative = source_dir / PurePosixPath(path)

    parts: list[str] = []
    for part in relative.parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)

    normalized = PurePosixPath(*parts)
    if not parts:
        normalized = PurePosixPath("index.html")
    elif path.endswith("/"):
        normalized /= "index.html"
    elif not normalized.suffix:
        normalized = normalized.with_suffix(".html")
    return DIST / Path(normalized.as_posix()), fragment


def check_diagram(path: Path) -> list[str]:
    """Catch missing artwork and broken local SVG references even on cached builds."""
    name = path.relative_to(DIST)
    try:
        svg = ET.parse(path).getroot()
    except ET.ParseError as error:
        return [f"{name}: invalid SVG: {error}"]

    errors = []
    ids = {node.get("id") for node in svg.iter() if node.get("id")}
    if svg.tag != "{http://www.w3.org/2000/svg}svg" or not svg.get("viewBox"):
        errors.append(f"{name}: expected an SVG with a viewBox")
    if svg.get("aria-roledescription") and svg.find(".//*[@data-drawing]") is None:
        errors.append(f"{name}: missing diagram artwork")
    for node in svg.iter():
        if node.tag.endswith(("}script", "}foreignObject")):
            errors.append(f"{name}: non-static diagram element {node.tag}")
        if node.tag.endswith("}use"):
            ref = node.get("href") or node.get("{http://www.w3.org/1999/xlink}href", "")
            if not ref.startswith("#") or ref[1:] not in ids:
                errors.append(f"{name}: missing illustration reference {ref}")
    return errors


def main() -> int:
    errors: list[str] = []
    if not DIST.exists():
        print(f"built site does not exist: {DIST}", file=sys.stderr)
        return 1

    pages: dict[Path, PageParser] = {}
    for path in sorted(DIST.rglob("*.html")):
        parser = PageParser()
        parser.feed(path.read_text(encoding="utf-8"))
        pages[path.resolve()] = parser

        duplicates = sorted(
            element_id for element_id, count in Counter(parser.ids).items() if count > 1
        )
        if duplicates:
            shown = ", ".join(duplicates[:5])
            errors.append(
                f"{path.relative_to(DIST)}: duplicate rendered HTML id(s): {shown}"
            )
        if parser.math_errors:
            errors.append(
                f"{path.relative_to(DIST)}: rendered {parser.math_errors} MathJax error node(s)"
            )

    for path in sorted(DIST.rglob("*")):
        if not path.is_file() or path.suffix not in TEXT_OUTPUT_SUFFIXES:
            continue
        output = path.read_text(encoding="utf-8")
        for reference in FORBIDDEN_RENDERED_REFERENCES:
            if reference in output:
                errors.append(
                    f"{path.relative_to(DIST)}: retired visual identity remains: {reference}"
                )

    retired_logo = DIST / "logo.svg"
    if retired_logo.exists():
        errors.append("retired visual identity was copied to the built site: logo.svg")

    # The main image must be an illustration from the repository. The
    # generated technical view is available separately for full detail.
    illustrations = {
        "/diagrams/" + hashlib.sha256(path.read_bytes()).hexdigest()[:20] + ".svg"
        for path in (ROOT / ".vitepress" / "illustrations").glob("*.svg")
    }
    checked_diagrams: set[Path] = set()
    for source in sorted(ROOT.rglob("*.md")):
        relative = source.relative_to(ROOT).as_posix()
        if not ARTICLE_RE.match(relative):
            continue
        output = output_for_source(source).resolve()
        parser = pages.get(output)
        if not parser:
            errors.append(f"{relative}: expected rendered page is missing")
            continue
        expected = len(re.findall(r"^(?:```|~~~)mermaid\s*$", source.read_text(encoding="utf-8"), re.M))
        if expected != len(parser.diagrams):
            errors.append(f"{relative}: expected {expected} static diagrams, found {len(parser.diagrams)}")
        for src in parser.diagrams:
            if src not in illustrations:
                errors.append(f"{relative}: missing checked-in illustration for {src}")
        details = [href for href in parser.hrefs if href.startswith("/diagrams/")]
        for src in parser.diagrams + details:
            diagram = DIST / src.lstrip("/")
            if not src.endswith(".svg") or not diagram.is_file():
                errors.append(f"{relative}: missing static SVG {src}")
            elif diagram not in checked_diagrams:
                errors.extend(check_diagram(diagram))
                checked_diagrams.add(diagram)
        if source_has_math(source) and not parser.math_containers:
            errors.append(f"{relative}: source math produced no MathJax container")

    checked_links: set[tuple[Path, str, Path, str]] = set()
    for source, parser in pages.items():
        for href in parser.hrefs:
            resolved = resolve_html_target(source, href)
            if not resolved:
                continue
            target, fragment = resolved
            target = target.resolve()
            key = (source, href, target, fragment)
            if key in checked_links:
                continue
            checked_links.add(key)

            target_parser = pages.get(target)
            if not target_parser:
                errors.append(
                    f"{source.relative_to(DIST)}: rendered link target is missing: {href}"
                )
                continue
            if fragment and fragment not in set(target_parser.ids):
                errors.append(
                    f"{source.relative_to(DIST)}: rendered anchor is missing: {href}"
                )

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    math_pages = sum(1 for parser in pages.values() if parser.math_containers)
    print(
        f"Built-site validation passed: {len(pages)} HTML pages, "
        + f"{sum(len(p.diagrams) for p in pages.values())} static diagrams, "
        + f"{math_pages} pages with rendered math."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
