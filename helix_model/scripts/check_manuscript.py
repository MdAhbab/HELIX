#!/usr/bin/env python3
"""Fail closed on manuscript citations, style, and pre-results integrity.

Checks every ``paper/*.tex`` file (the paper folder beside the repository) for
en/em dashes, every cited key against ``references.bib``, the main abstract
length (150 words), and that ``results.tex``
holds no measured value (decimal number, percentage, or plus-minus) until real
results exist. Prose that describes the planned comparisons is allowed.

Usage (from the repository root):  python helix_model/scripts/check_manuscript.py
"""

from __future__ import annotations

import re
from pathlib import Path

# helix_model/scripts/check_manuscript.py -> repository root (project/); the paper sits beside it
ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT.parent / "paper"


def _without_comments(text: str) -> str:
    return "\n".join(line.split("%", 1)[0] for line in text.splitlines())


def main() -> None:
    tex_paths = sorted(PAPER.glob("*.tex"))
    if not tex_paths:
        raise SystemExit(f"No manuscript TeX sources found in {PAPER}")
    texts = {path: path.read_text(encoding="utf-8") for path in tex_paths}
    combined = "\n".join(_without_comments(text) for text in texts.values())

    bad_style = [
        str(path.relative_to(PAPER.parent))
        for path, text in texts.items()
        if "—" in text or "–" in text or r"\textemdash" in text
    ]
    if bad_style:
        raise SystemExit(f"En/em dash found in manuscript sources: {bad_style}")

    citation_keys: set[str] = set()
    for payload in re.findall(r"\\cite\w*\{([^}]+)\}", combined):
        citation_keys.update(key.strip() for key in payload.split(","))
    bibliography = (PAPER / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)", bibliography))
    missing = sorted(citation_keys - bib_keys)
    if missing:
        raise SystemExit(f"Citations missing from references.bib: {missing}")

    results_path = PAPER / "results.tex"
    if results_path.is_file():
        results = _without_comments(results_path.read_text(encoding="utf-8"))
        measured = re.findall(r"\d+(?:\.\d+)?\s*\\%|\d+\.\d+|\\pm", results)
        if measured:
            raise SystemExit(
                "paper/results.tex contains result-like values before real results: "
                f"{measured[:5]}"
            )

    main_path = PAPER / "main.tex"
    if main_path not in texts:
        raise SystemExit("paper/main.tex not found")
    main_tex = _without_comments(texts[main_path])
    abstract_match = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}",
        main_tex,
        flags=re.DOTALL,
    )
    if abstract_match is None:
        raise SystemExit("Main manuscript abstract not found")
    abstract = re.sub(r"\\[a-zA-Z*]+(?:\[[^]]*\])?(?:\{([^{}]*)\})?", r" \1 ", abstract_match.group(1))
    abstract = re.sub(r"[^A-Za-z0-9'-]+", " ", abstract)
    abstract_words = abstract.split()
    if len(abstract_words) > 150:
        raise SystemExit(f"Abstract exceeds 150 words: {len(abstract_words)}")

    print(
        f"Manuscript checks passed: {len(tex_paths)} TeX files, {len(citation_keys)} cited "
        f"keys, {len(abstract_words)} abstract words, no result values in results.tex"
    )


if __name__ == "__main__":
    main()
