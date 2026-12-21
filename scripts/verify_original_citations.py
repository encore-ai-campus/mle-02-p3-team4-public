"""Find verified inline reference anchors in existing PDFs. No network or DB."""
import argparse
import hashlib
import json
import logging
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
PID = re.compile(r"\d{4}\.\d{4,5}")
REF = re.compile(r"(?im)^\s*(?:references|bibliography)\s*$")
NUMBER = re.compile(r"(?m)^[ 	]*\[(\d{1,4})\][ 	]+")
NUMBER_DOT = re.compile(r"(?m)^[ 	]*(\d{1,4})\.[ 	]+(?=[A-Z])")
INLINE = re.compile(r"\[\s*(\d{1,4}(?:\s*[,;]\s*\d{1,4})*)\s*\]")
ARXIV = re.compile(r"(?:arxiv:\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)


def normalized(value):
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


AUTHOR_RECORD = re.compile(r"(?m)^[ 	]*(?P<author>[^\n]{3,220}?)\.[ 	]+(?P<year>(?:19|20)\d{2}[a-z]?)\.[ 	]*")


def author_marker(refs, first_author, title):
    """The first author's full name and exact title must match; a shared author-year is rejected."""
    fullname = normalized(first_author or "")
    surname = fullname.split()[-1] if fullname else ""
    if not surname or len(title.split()) < 4:
        return None
    marks = list(AUTHOR_RECORD.finditer(refs))
    selected = []
    for i, mark in enumerate(marks):
        entry = refs[mark.start():marks[i+1].start() if i+1 < len(marks) else len(refs)]
        normalized_author = normalized(mark["author"])
        if normalized_author.startswith(fullname + " ") or normalized_author == fullname:
            if f" {title} " in f" {normalized(entry[mark.end()-mark.start():])} ":
                selected.append((mark["year"], entry))
    if len(selected) != 1:
        return None
    year, entry = selected[0]
    if sum(year == mark["year"] and surname in normalized(mark["author"]).split() for mark in marks) != 1:
        return None
    text = re.escape(surname) + r"\s+et al\."
    marker = re.compile(r"\(" + text + r"\s*,\s*" + year + r"\)|(?<![\w-])" + text
                        + r"\s*\(" + year + r"\)", re.I)
    return marker, entry


def locate(pages, target, title, first_author=None):
    """Require a uniquely matched bibliography entry and an actual inline anchor.

    Page offsets refer to raw pypdf-extracted Python character positions, not PDF bytes.
    Only exact bracketed, uniquely mapped author-year citations or explicit arXiv identifiers in main text are
    accepted. Unmatched styles are reported rather than guessed.
    """
    source = [(i, REF.search(txt)) for i, txt in enumerate(pages)]
    ref = next(((i, m) for i, m in source if m), None)
    if ref is None:
        return {"status": "references_boundary_missing"}
    body = [*pages[:ref[0]], pages[ref[0]][:ref[1].start()]]
    norm_title = normalized(title or "")
    ref_detail, author_detail = None, None
    record = None
    if ref is not None:
        i, match = ref
        refs = pages[i][match.end():] + "\n" + "\n".join(pages[i + 1 :])
        author_detail = author_marker(refs, first_author, norm_title)
        marks = list(NUMBER.finditer(refs))
        dotted = list(NUMBER_DOT.finditer(refs))
        # Number-dot is less specific: require a coherent run starting at 1,
        # and never mix bibliography numbering styles or assume appendix headings are references.
        run = []
        for hit in dotted:
            n = int(hit[1])
            if not run and n != 1:
                continue
            if n != len(run) + 1:
                break
            run.append(hit)
        if len(run) >= 3 and len(run) > len(marks):
            marks = run
            if len(dotted) > len(run):
                following = next((m for m in dotted if m.start() > run[-1].start()), None)
                if following:
                    refs = refs[:following.start()]
        matching = []
        for j, mark in enumerate(marks):
            entry = refs[mark.end():marks[j + 1].start() if j + 1 < len(marks) else len(refs)]
            ids = set(ARXIV.findall(entry))
            explicit = target in ids and len(ids) == 1
            title_match = len(norm_title.split()) >= 4 and f" {norm_title} " in f" {normalized(entry)} "
            if explicit or (title_match and not ids - {target}):
                matching.append((mark[1], entry, "numbered_exact_arxiv" if explicit else "numbered_exact_title"))
        if len(matching) == 1 and sum(mark[1] == matching[0][0] for mark in marks) == 1:
            ref_detail = matching[0]
        elif matching:
            record = "ambiguous_reference"
    grouped = False
    for page, txt in enumerate(body, 1):
        if author_detail:
            hit = author_detail[0].search(txt)
            if hit:
                return found(page, txt, hit, "author_year_exact_title_first_author", author_detail[1])
        for hit in ARXIV.finditer(txt):
            if hit[1] == target:
                return found(page, txt, hit, "inline_exact_arxiv", None)
        if ref_detail:
            for hit in INLINE.finditer(txt):
                nums = re.findall(r"\d+", hit[1])
                if nums == [ref_detail[0]]:
                    return found(page, txt, hit, ref_detail[2], ref_detail[1])
                grouped |= ref_detail[0] in nums
    if ref_detail:
        return {"status": "shared_marker_ambiguous" if grouped else "inline_anchor_missing"}
    return {"status": record or ("bibliography_entry_unverified" if ref else "references_boundary_missing")}


def found(page, txt, hit, method, bibliography):
    start, end = max(0, hit.start() - 130), min(len(txt), hit.end() + 70)
    excerpt = txt[start:end]
    return {"status": "recovered", "method": method, "page": page,
            "offset_domain": "pypdf_raw_page_codepoints", "source_excerpt_sha256": hashlib.sha256(excerpt.encode()).hexdigest(),
            "start": start, "end": end, "citation_start": hit.start(), "citation_end": hit.end(),
            "source_excerpt": excerpt, "citation_marker": hit[0], "bibliography_excerpt": bibliography.strip()[:600] if bibliography else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requests", required=True, type=Path, help="local JSON array of edge/title requests")
    ap.add_argument("--output", required=True, type=Path, help="new directory below data_private")
    args = ap.parse_args()
    private = (ROOT / "data_private").resolve()
    target = args.output.resolve()
    if private not in target.parents or not target.parent.is_dir() or target.exists():
        ap.error("새 비공개 출력 디렉터리만 허용합니다.")
    # Import only the frozen seed IDs and path resolver. Neither is a network request.
    from collect_papers import SEEDS
    from fetch_fulltext import file_of
    import subprocess
    subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", "--",
                    str((target / "records.jsonl").relative_to(ROOT))], check=True)
    inputs = json.loads(args.requests.read_text())
    if not isinstance(inputs, list):
        ap.error("요청은 목록이어야 합니다.")
    seen, rows, cache = set(), [], {}
    for item in inputs:
        edge = item["edge"]
        if edge in seen:
            continue
        seen.add(edge)
        match = re.fullmatch(r"E:(\d{4}\.\d{4,5})>(\d{4}\.\d{4,5})", edge)
        if not match or match[1] not in SEEDS:
            rows.append({"edge": edge, "status": "source_outside_seed_scope"})
            continue
        citing, target_pid = match.groups()
        pdf = file_of(citing)
        if citing not in cache:
            try:
                from io import BytesIO
                with pdf.open("rb") as stream:
                    blob = stream.read(64 * 1024 * 1024 + 1)
                if len(blob) > 64 * 1024 * 1024:
                    raise ValueError("local PDF exceeds size bound")
                sha = hashlib.sha256(blob).hexdigest()
                text = [page.extract_text() or "" for page in PdfReader(BytesIO(blob)).pages]
                cache[citing] = (sha, text, None)
            except FileNotFoundError:
                cache[citing] = (None, (), "pdf_missing")
            except Exception:
                cache[citing] = (None, (), "pdf_parse_error")
        sha, pages, error = cache[citing]
        out = {"status": error} if error else locate(pages, target_pid, item.get("title"), item.get("first_author"))
        if out["status"] == "recovered":
            out["source_pdf_sha256"] = sha
        rows.append({"edge": edge, "target_title": item.get("title"), "control": bool(item.get("control")), **out})
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    target.mkdir(mode=0o700, exist_ok=False)
    raw_tmp = target / ".records.jsonl.tmp"
    with raw_tmp.open("x", encoding="utf-8") as fh:
        raw_tmp.chmod(0o600)
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    raw_tmp.rename(target / "records.jsonl")
    summary = {"requests": len(rows), "statuses": counts, "pdfs_read": len(cache), "status": "complete"}
    temp = target / ".summary.json.tmp"
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.chmod(0o600)
    temp.rename(target / "summary.json")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError):
        raise SystemExit("로컬 원문 검증을 안전하게 완료하지 못했습니다.") from None
