#!/usr/bin/env python3
"""Verify that the book contains MathML and no reader-visible Pandoc TeX fallbacks."""

import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

MATH = "{http://www.w3.org/1998/Math/MathML}math"
SPAN = "{http://www.w3.org/1999/xhtml}span"


def validate(path: Path) -> int:
    count = 0
    fallbacks = []
    with ZipFile(path) as book:
        for name in book.namelist():
            if not name.endswith(".xhtml"):
                continue
            page = ET.fromstring(book.read(name))
            count += sum(1 for _ in page.iter(MATH))
            # Valid MathML can carry a TeX annotation. Only inspect the visible
            # math spans Pandoc emits when it cannot convert an expression.
            for span in page.iter(SPAN):
                if "math" not in span.get("class", "").split():
                    continue
                text = " ".join((span.text or "").split())
                if text.startswith("$") and text.endswith("$"):
                    fallbacks.append(f"{name}: {text[:120]}")

    if fallbacks:
        noun = "fallback" if len(fallbacks) == 1 else "fallbacks"
        print(f"EPUB contains {len(fallbacks)} raw TeX {noun}.", file=sys.stderr)
        for example in fallbacks[:5]:
            print(example, file=sys.stderr)
        return 1
    if count == 0:
        print("No MathML equations found in the EPUB.", file=sys.stderr)
        return 1
    print(f"Validated {count} MathML equations in the EPUB.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 scripts/validate_epub_math.py BOOK.epub")
    sys.exit(validate(Path(sys.argv[1])))
