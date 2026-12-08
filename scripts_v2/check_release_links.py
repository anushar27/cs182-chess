#!/usr/bin/env python3
"""Check inline Markdown links against files available in a Git checkout."""

import posixpath
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[([^\[\]]+)\]\((<[^>]+>|[^()\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$", re.MULTILINE)


def headings(path):
    anchors = set()
    for heading in HEADING.findall(path.read_text()):
        base = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        anchor = base
        index = 0
        while anchor in anchors:
            index += 1
            anchor = f"{base}-{index}"
        anchors.add(anchor)
    return anchors


def main():
    tracked = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
                  .decode().rstrip("\0").split("\0"))
    directories = {str(parent) for file in tracked for parent in Path(file).parents}
    docs = [file for file in sorted(tracked) if file.endswith(".md") and
            (file in {"README.md", "README_v2.md", "PROJECT_RESULTS.md"} or
             file.startswith(("docs_v2/", "runs_v2/long_study/", "paper/")))]
    errors = []
    count = 0
    for file in docs:
        for match in LINK.finditer((ROOT / file).read_text()):
            link = urlsplit(match[2].strip("<>"))
            if link.scheme or link.netloc:
                continue
            count += 1
            target = posixpath.normpath(posixpath.join(posixpath.dirname(file), unquote(link.path))) if link.path else file
            if target not in tracked | directories:
                errors.append(f"{file}: missing {match[2]}")
            elif link.fragment and target.endswith(".md") and unquote(link.fragment) not in headings(ROOT / target):
                errors.append(f"{file}: missing anchor {match[2]}")
    for error in errors:
        print(error)
    print(f"Checked {count} relative links in {len(docs)} documents. {len(errors)} errors.")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
