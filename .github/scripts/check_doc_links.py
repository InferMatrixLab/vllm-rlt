"""Check repository-local links and section anchors in published docs."""

import re
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

LINKS = re.compile(r'\]\(([^\s)]+)\)|\b(?:href|src|srcset)="([^"]+)"')
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.M)
FENCED_CODE = re.compile(r"^ {0,3}(`{3,}|~{3,}).*?^ {0,3}\1[ \t]*$", re.M | re.S)


def markdown_body(path: Path) -> str:
    return FENCED_CODE.sub("", path.read_text(encoding="utf-8"))


def markdown_anchors(text: str) -> set[str]:
    counts: Counter[str] = Counter()
    anchors = set()
    for title in HEADING.findall(text):
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        occurrence = counts[slug]
        counts[slug] += 1
        anchors.add(f"{slug}-{occurrence}" if occurrence else slug)
    return anchors


def main() -> None:
    root = Path.cwd()
    files = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                "README.md",
                "CONTRIBUTING.md",
                "CHANGELOG.md",
                "docs/*.md",
                "examples/README.md",
                "benchmarks/README.md",
            ]
        )
        .decode()
        .split("\0")
    )
    failures = []
    anchors: dict[Path, set[str]] = {}
    for path in map(Path, filter(None, files)):
        for destination in LINKS.finditer(markdown_body(path)):
            link = destination[1] or destination[2]
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path.resolve()
            if not target.is_relative_to(root) or not target.exists():
                failures.append(f"{path}: missing target {link}")
                continue
            if url.fragment and target.suffix == ".md":
                if target not in anchors:
                    anchors[target] = markdown_anchors(markdown_body(target))
                if unquote(url.fragment) not in anchors[target]:
                    failures.append(f"{path}: missing section {link}")
            if url.fragment and target.suffix == ".svg":
                if f'id="{unquote(url.fragment)}"' not in target.read_text(encoding="utf-8"):
                    failures.append(f"{path}: missing SVG fragment {link}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
