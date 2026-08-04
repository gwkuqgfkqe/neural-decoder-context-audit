"""Resolve every DOI in a TeX reference list and emit concise CSL metadata.

This read-only audit is intentionally separate from manuscript generation.  It
does not modify the bibliography or accept network metadata without human
review.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


DOI_PATTERN = re.compile(r"https://doi\.org/([^}\s]+)", re.IGNORECASE)


def _year(message: dict) -> int | None:
    for key in ("issued", "published-print", "published-online", "created"):
        parts = message.get(key, {}).get("date-parts", [])
        if parts and parts[0]:
            return int(parts[0][0])
    return None


def resolve(doi: str) -> dict:
    request = Request(
        "https://doi.org/" + quote(doi, safe="/"),
        headers={
            "Accept": "application/vnd.citationstyles.csl+json",
            "User-Agent": "NeuralDecoderContextAudit-reference-check/0.6",
        },
    )
    with urlopen(request, timeout=30) as response:
        message = json.load(response)
    authors = []
    for author in message.get("author", []):
        family = author.get("family") or author.get("literal")
        given = author.get("given")
        if family:
            authors.append(", ".join(part for part in (family, given) if part))
    return {
        "doi": doi,
        "title": message.get("title"),
        "authors": authors,
        "container": message.get("container-title"),
        "year": _year(message),
        "volume": message.get("volume"),
        "issue": message.get("issue"),
        "page": message.get("page"),
        "publisher": message.get("publisher"),
        "type": message.get("type"),
        "url": message.get("URL"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("references", type=Path)
    arguments = parser.parse_args()
    text = arguments.references.read_text(encoding="utf-8")
    dois = list(dict.fromkeys(match.rstrip(".,;") for match in DOI_PATTERN.findall(text)))
    records = []
    failed = []
    for doi in dois:
        try:
            records.append(resolve(doi))
        except Exception as error:  # network and registry failures are reported together
            failed.append({"doi": doi, "error": str(error)})
    print(
        json.dumps(
            {"resolved": records, "failed": failed},
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
