"""Read-only proof for two pinned public REPLUG PDF editions; no indexing."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re

from pypdf import PdfReader

from verify_original_citations import locate, normalized

PREPRINT_SHA = "3c24ff147c4912a9678d778f879016099d03619267ff8b252e46a2c818b9432b"
PUBLISHED_SHA = "8875a886e36202f4864a6ed4ea2aa6783adc38148e9abf15f3e66a939f9f875c"
L2_TITLE = "Llama 2: Open Foundation and Fine-Tuned Chat Models"
MARKER = re.compile(r"LLaMA\s*\(Touvron\s+et al\.,\s*2023\)", re.I)
ENTRY = re.compile(
    r"(?m)^Hugo Touvron, [\s\S]{1,1300}?\. 2023\. Llama 2: "
    r"Open foundation and fine-\s*tuned chat models\."
)


def read_pinned(path, expected_sha, page_count):
    with path.open("rb") as source:
        blob = source.read(8 * 1024 * 1024 + 1)
    if len(blob) > 8 * 1024 * 1024 or hashlib.sha256(blob).hexdigest() != expected_sha:
        raise ValueError("PDF bytes do not match the pinned edition")
    pages = PdfReader(io.BytesIO(blob)).pages
    if len(pages) != page_count:
        raise ValueError("unexpected PDF page count")
    text = [page.extract_text() or "" for page in pages]
    if "replug retrieval augmented black box language models" not in normalized(text[0]):
        raise ValueError("REPLUG title not confirmed")
    return text


def audit(preprint, published):
    old = read_pinned(preprint, PREPRINT_SHA, 12)
    new = read_pinned(published, PUBLISHED_SHA, 14)
    if not re.search(r"arXiv:\s*2301\.12652v4", old[0]):
        raise ValueError("preprint edition marker not confirmed")
    old_status = locate(old, "2307.09288", L2_TITLE, "Hugo Touvron")["status"]
    if old_status != "bibliography_entry_unverified" or re.search(r"\b(?:LLaMA|Touvron)\b", "\n".join(old), re.I):
        raise ValueError("preprint negative control did not match")
    inline = list(MARKER.finditer(new[5]))
    refs = list(ENTRY.finditer(new[10]))
    if len(inline) != 1 or len(refs) != 1:
        raise ValueError("published inline/reference proof is not unique")
    def anchor(match, page):
        return {
            "page": page, "start": match.start(), "end": match.end(),
            "text_sha256": hashlib.sha256(match.group().encode()).hexdigest(),
        }
    return {
        "scope": "edition_comparison_only",
        "eligible_for_ranking": False,
        "preprint": {
            "edition": "arXiv:2301.12652v4", "sha256": PREPRINT_SHA,
            "locator_status": old_status, "status": "not_verified_in_pinned_preprint",
        },
        "publication": {
            "edition": "2024.naacl-long.463", "sha256": PUBLISHED_SHA,
            "target": "2307.09288", "status": "citation_resolved",
            "offset_domain": "pypdf_raw_page_codepoints",
            "inline": anchor(inline[0], 6), "bibliography": anchor(refs[0], 11),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprint", type=Path, required=True)
    parser.add_argument("--publication", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.preprint, args.publication), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Edition audit declined: {exc}\n")


if __name__ == "__main__":
    main()
