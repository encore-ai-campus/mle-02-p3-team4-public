"""논문 계보 GraphRAG PoC: 시드 논문 메타데이터와 인용 관계 수집 (표준 라이브러리만 사용).

데이터 출처 (공식 API만 사용, 크롤링 없음)
- OpenAlex  (CC0)        : 제목, 저자(ID), 연도, 피인용수, 초록, 참고문헌 목록
- Semantic Scholar (S2)  : 인용 문맥 문장(contexts), 인용 의도(intents), 영향력 인용 여부
  * S2 API 라이선스는 비상업 연구·교육용이며 데이터 재배포를 금지한다.
    그래서 S2 결과는 공개 저장소에 커밋하지 않고 data_private/ 아래에 둔다 (.gitignore).

사용법
  python scripts/collect_papers.py                  # 키 없이 (공유 한도, 429 나면 자동 재시도)
  OPENALEX_API_KEY=... S2_API_KEY=... python scripts/collect_papers.py
"""
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "data"
PRIVATE = ROOT / "data_private"

# RAG·LLM 계보의 뼈대가 되는 시드 33편 (arXiv ID)
SEEDS = """1706.03762 1810.04805 2005.14165 2005.11401 2002.08909 2004.04906 2007.01282
2004.12832 2112.04426 2208.03299 2301.12652 2302.00083 2310.11511 2305.06983 2401.15884
2212.10496 2404.16130 2309.15217 2307.03172 2210.03629 2302.04761 2201.11903 2203.02155
2302.13971 2307.09288 2312.10997 2202.03629 1809.09600 2009.02252 2112.09118 2212.10509
2405.14831 2210.03350""".split()

UA = {"User-Agent": "paper-lineage-graphrag-poc/0.1"}


# ==============================================================
# 공개 API 요청.
# 입력: URL, 본문, 헤더, 시도 횟수 / 반환: 응답 JSON
# ==============================================================
def http_json(url, data=None, headers=None, tries=8):
    h = dict(UA, **(headers or {}))
    body = None
    if data is not None:
        body = json.dumps(data).encode()
        h["Content-Type"] = "application/json"
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=body, headers=h)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and i < tries - 1:
                time.sleep(3 * (i + 1))
                continue
            raise


# ==============================================================
# 초록을 되살린다.
# 입력: OpenAlex 의 단어 위치 표 / 반환: 초록 글
# ==============================================================
def abstract_from_index(ii):
    if not ii:
        return ""
    words = []
    for w, pos in ii.items():
        for p in pos:
            if p >= len(words):
                words.extend([None] * (p + 1 - len(words)))
            words[p] = w
    return " ".join(w for w in words if w)


# ==============================================================
# 시드 논문 정보를 모은다.
# 입력: 없음 / 반환: 수집 파일
# ==============================================================
def collect_openalex():
    key = os.environ.get("OPENALEX_API_KEY")
    flt = "doi:" + "|".join(f"10.48550/arxiv.{s}" for s in SEEDS)
    sel = "id,doi,title,publication_year,cited_by_count,authorships,referenced_works,abstract_inverted_index,primary_topic,ids,open_access"
    q = {"filter": flt, "per-page": 50, "select": sel}
    if key:
        q["api_key"] = key
    d = http_json("https://api.openalex.org/works?" + urllib.parse.urlencode(q, safe=":|,/"))
    works = d["results"]
    ax = {w["id"]: (w["ids"].get("arxiv") or "").split("/")[-1] for w in works}
    out = []
    for w in works:
        out.append({
            "arxiv": ax[w["id"]],
            "openalex": w["id"].split("/")[-1],
            "title": w["title"],
            "year": w["publication_year"],
            "cited_by": w["cited_by_count"],
            "oa": (w.get("open_access") or {}).get("oa_status"),
            "topic": (w.get("primary_topic") or {}).get("display_name"),
            "authors": [[a["author"]["display_name"], (a["author"].get("id") or "").split("/")[-1]]
                        for a in w["authorships"][:12]],
            "n_authors": len(w["authorships"]),
            "refs_internal": [ax[r] for r in w["referenced_works"] if r in ax],
            "n_refs": len(w["referenced_works"]),
            "abstract": abstract_from_index(w.get("abstract_inverted_index")),
        })
    # 초록은 출판사 저작권이 있어 공개 저장소용 파일에서는 빼고 data_private에만 둔다
    PRIVATE.mkdir(exist_ok=True)
    (PRIVATE / "openalex_seed_works_with_abstracts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    public = [{k: v for k, v in w.items() if k != "abstract"} for w in out]
    PUBLIC.mkdir(exist_ok=True)
    (PUBLIC / "openalex_seed_works.json").write_text(json.dumps(public, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"OpenAlex: {len(out)} works, internal edges {sum(len(x['refs_internal']) for x in out)}")


# ==============================================================
# 시드 논문의 인용 문장을 모은다.
# 입력: 없음 / 반환: 수집 파일
# ==============================================================
def collect_s2():
    key = os.environ.get("S2_API_KEY")
    hdr = {"x-api-key": key} if key else {}
    base = "https://api.semanticscholar.org/graph/v1"
    fields = "paperId,externalIds,title,year,venue,authors,abstract,tldr,citationCount,influentialCitationCount,openAccessPdf,publicationDate"
    papers = http_json(f"{base}/paper/batch?fields={fields}", data={"ids": [f"arXiv:{s}" for s in SEEDS]}, headers=hdr)
    papers = [p for p in papers if p]
    ax = {p["paperId"]: p["externalIds"].get("ArXiv") for p in papers}
    edges, total, with_ctx = [], 0, 0
    for p in papers:
        url = f"{base}/paper/{p['paperId']}/references?fields=contexts,intents,isInfluential,paperId,title,year&limit=1000"
        refs = http_json(url, headers=hdr).get("data", [])
        for r in refs:
            total += 1
            if r.get("contexts"):
                with_ctx += 1
            cid = (r.get("citedPaper") or {}).get("paperId")
            if cid in ax:
                edges.append({"citing": ax[p["paperId"]], "cited": ax[cid], "intents": r.get("intents"),
                              "influential": r.get("isInfluential"), "contexts": (r.get("contexts") or [])[:5]})
        time.sleep(1.1)  # 키 사용 시 1 RPS 제한
    out = {
        "stats": {"total_refs": total, "refs_with_context": with_ctx},
        "papers": [{"arxiv": p["externalIds"].get("ArXiv"), "s2": p["paperId"], "title": p["title"], "year": p["year"],
                    "venue": p.get("venue"), "citations": p.get("citationCount"),
                    "influential": p.get("influentialCitationCount"), "tldr": (p.get("tldr") or {}).get("text"),
                    "authors": [[a["name"], a["authorId"]] for a in p["authors"][:12]],
                    "oa_pdf": (p.get("openAccessPdf") or {}).get("url") or None} for p in papers],
        "edges": edges,
    }
    PRIVATE.mkdir(exist_ok=True)
    (PRIVATE / "s2_seed_graph.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"S2: {len(papers)} papers, {len(edges)} internal edges, refs with context {with_ctx}/{total}")


if __name__ == "__main__":
    collect_openalex()
    collect_s2()
