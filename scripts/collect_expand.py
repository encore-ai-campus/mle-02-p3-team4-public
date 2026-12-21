"""시드 33편에서 RAG·LLM 논문 집합을 수백 편 규모로 넓힌다 (OpenAlex + Semantic Scholar 공식 API, 표준 라이브러리만).

선정 방법 (재현 가능하게 규칙으로만)
  1. 후속 논문: RAG 계열 시드(범용 LLM·Transformer 등 제외)를 인용한 논문을 OpenAlex에서 피인용 순으로 받아,
     시드를 2편 이상 인용하고 제목·초록에 검색·지식·QA·환각 관련 단어가 있는 것만 남긴다.
  2. 기반 논문: 시드 3편 이상이 공통으로 인용한 선행 논문 (S2 참고문헌 기준).
  3. 점수 = 인용한 시드 수 × 2 + log10(피인용수) 로 정렬해 상위 --target 편.
결과 (모든 논문은 pid로 구분: arXiv ID가 있으면 그것, 없으면 OpenAlex W ID)
  data/expanded/papers.json                     공개용 메타데이터(초록 제외, CC0)
  data_private/expanded/openalex_with_abstracts.json
  data_private/expanded/s2_graph.json          {papers, edges(contexts 포함)}  ← S2 재배포 금지라 비공개
실행: python scripts/collect_expand.py --target 600   (S2 참고문헌 호출이 논문 수만큼이라 키 없으면 30분 이상 걸릴 수 있음)
     python scripts/collect_expand.py --target 600 --skip-s2   (OpenAlex만, 수 분)
"""
import argparse
import json
import math
import os
import re
import time
import urllib.parse
from pathlib import Path

from collect_papers import http_json, abstract_from_index

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "data" / "expanded"
PRIV = ROOT / "data_private" / "expanded"
GENERIC = {"1706.03762", "1810.04805", "2005.14165", "2201.11903", "2203.02155", "2302.13971", "2307.09288"}
KEYWORDS = re.compile(r"retriev|\bRAG\b|knowledge|question answering|open-domain|hallucinat|grounded|grounding|"
                      r"multi-hop|multihop|faithful|citation|fact|search engine|tool|long context|dense passage|reranking",
                      re.I)
SEL = "id,doi,title,publication_year,cited_by_count,authorships,referenced_works,abstract_inverted_index,ids,primary_topic"


# ==============================================================
# OpenAlex 조회 1회.
# 입력: 검색 조건 / 반환: OpenAlex 응답
# ==============================================================
def oa_get(params):
    key = os.environ.get("OPENALEX_API_KEY")
    if key:
        params["api_key"] = key
    return http_json("https://api.openalex.org/works?" + urllib.parse.urlencode(params, safe=":|,/"))


# ==============================================================
# arXiv ID 가 있으면 그것, 없으면 OpenAlex ID.
# 입력: OpenAlex 논문 / 반환: pid
# ==============================================================
def pid_of(w):
    ax = (w.get("ids") or {}).get("arxiv")
    if ax:
        return ax.rstrip("/").split("/")[-1]
    doi = (w.get("doi") or "").lower()
    m = re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", doi)
    return m.group(1) if m else w["id"].split("/")[-1]


# ==============================================================
# 확장할 논문을 고른다.
# 입력: 목표 수, 페이지 수 / 반환: (시드, 고른 논문)
# ==============================================================
def collect_openalex(target, pages):
    seeds = json.loads((ROOT / "data" / "openalex_seed_works.json").read_text(encoding="utf-8"))
    seed_w = {s["openalex"]: s["arxiv"] for s in seeds}
    rag_seed_w = [w for w, a in seed_w.items() if a not in GENERIC]
    cand = {}
    # 시드 ID가 많으면 URL이 길어지므로 나눠서 요청
    for chunk in (rag_seed_w[:13], rag_seed_w[13:]):
        # 키 없이는 cursor 페이징이 막혀 있어(401) page= 번호로 넘긴다 (상위 10,000건까지 허용)
        for page in range(1, pages + 1):
            d = oa_get({"filter": "cites:" + "|".join(chunk) + ",publication_year:>2017",
                        "sort": "cited_by_count:desc", "per-page": 200, "select": SEL, "page": page})
            for w in d["results"]:
                cand[w["id"]] = w
            if len(d["results"]) < 200:
                break
    print(f"OpenAlex 후보 {len(cand)}편")
    seed_set = set(seed_w)
    scored = []
    for w in cand.values():
        wid = w["id"].split("/")[-1]
        if wid in seed_set:
            continue
        refs = {r.split("/")[-1] for r in w.get("referenced_works") or []}
        n_seed = len(refs & seed_set)
        text = (w.get("title") or "") + " " + abstract_from_index(w.get("abstract_inverted_index"))
        if n_seed < 2 or not KEYWORDS.search(text):
            continue
        score = n_seed * 2 + math.log10(1 + (w.get("cited_by_count") or 0))
        scored.append((score, n_seed, w))
    scored.sort(key=lambda x: -x[0])
    picked = scored[:target]
    print(f"조건 통과 {len(scored)}편 → 상위 {len(picked)}편 선정")
    return seeds, picked


# ==============================================================
# 여러 시드가 함께 인용한 기반 논문을 찾는다.
# 입력: 시드, 최소 시드 수 / 반환: [(단계, 인용 수, 논문)]
# ==============================================================
def fetch_foundations(seeds, min_seeds):
    from collections import Counter
    # 시드의 참고문헌 전체를 OpenAlex에서 받아 센다
    ids = "|".join(s["openalex"] for s in seeds)
    d = oa_get({"filter": "openalex:" + ids, "per-page": 50, "select": "id,referenced_works"})
    cnt = Counter(r.split("/")[-1] for w in d["results"] for r in w["referenced_works"])
    seed_set = {s["openalex"] for s in seeds}
    top = [w for w, c in cnt.most_common() if c >= min_seeds and w not in seed_set]
    works = []
    for i in range(0, len(top), 50):
        d = oa_get({"filter": "openalex:" + "|".join(top[i:i + 50]), "per-page": 50, "select": SEL})
        works += d["results"]
    print(f"기반 논문(시드 {min_seeds}편+ 공통 인용) {len(works)}편")
    return [(0, cnt[w["id"].split("/")[-1]], w) for w in works]


# ==============================================================
# 저장 형식으로 바꾼다.
# 입력: 논문 목록, 역할 / 반환: 행 목록
# ==============================================================
def to_rows(picked, role):
    rows = []
    for score, n_seed, w in picked:
        rows.append({
            "pid": pid_of(w), "openalex": w["id"].split("/")[-1], "doi": w.get("doi"), "title": w.get("title"),
            "year": w.get("publication_year"), "cited_by": w.get("cited_by_count"), "role": role,
            "n_seed_links": n_seed, "topic": (w.get("primary_topic") or {}).get("display_name"),
            "authors": [[a["author"]["display_name"], (a["author"].get("id") or "").split("/")[-1]]
                        for a in (w.get("authorships") or [])[:12]],
            "refs": [r.split("/")[-1] for r in w.get("referenced_works") or []],
            "abstract": abstract_from_index(w.get("abstract_inverted_index")),
        })
    return rows


# ==============================================================
# Semantic Scholar 에서 인용 문장을 모은다.
# 입력: 논문 행 / 반환: {papers, edges}
# ==============================================================
def collect_s2(rows):
    key = os.environ.get("S2_API_KEY")
    hdr = {"x-api-key": key} if key else {}
    base = "https://api.semanticscholar.org/graph/v1"
    ids = []
    for r in rows:
        if re.match(r"^\d{4}\.\d{4,5}$", r["pid"]):
            ids.append(f"ARXIV:{r['pid']}")
        elif r.get("doi"):
            ids.append("DOI:" + r["doi"].replace("https://doi.org/", ""))
        else:
            ids.append(None)
    fields = "paperId,externalIds,title,year,venue,authors,tldr,citationCount,influentialCitationCount"
    part_p = PRIV / "s2_graph.partial.json"
    part = json.loads(part_p.read_text(encoding="utf-8")) if part_p.exists() else {}
    s2 = part.get("_s2_batch") or [None] * len(rows)
    for i in (range(0, len(rows), 400) if not part.get("_s2_batch") else []):
        chunk = [(j, x) for j, x in enumerate(ids[i:i + 400], start=i) if x]
        res = http_json(f"{base}/paper/batch?fields={fields}", data={"ids": [x for _, x in chunk]}, headers=hdr)
        for (j, _), p in zip(chunk, res):
            s2[j] = p
        time.sleep(1.5)
    by_s2 = {p["paperId"]: rows[j]["pid"] for j, p in enumerate(s2) if p}
    print(f"S2 매칭 {len(by_s2)}/{len(rows)}편")
    edges = part.get("edges", [])
    done = set(part.get("_done", []))
    papers = [{"pid": rows[j]["pid"], "s2": p["paperId"], "title": p["title"], "year": p.get("year"),
               "venue": p.get("venue"), "citations": p.get("citationCount"),
               "influential": p.get("influentialCitationCount"), "tldr": (p.get("tldr") or {}).get("text"),
               "authors": [[a["name"], a["authorId"]] for a in p["authors"][:12]]}
              for j, p in enumerate(s2) if p]

    def save_partial():  # 체크포인트: 중간에 멈춰도 받은 만큼은 적재에 쓸 수 있게
        part_p.write_text(json.dumps({"papers": papers, "edges": edges, "_done": sorted(done), "_s2_batch": s2},
                                     ensure_ascii=False), encoding="utf-8")
    if done:
        print(f"  이어받기: 이미 받은 논문 {len(done)}편, 엣지 {len(edges)}")
    for n, (j, p) in enumerate((j, p) for j, p in enumerate(s2) if p):
        if rows[j]["pid"] in done:
            continue
        try:
            refs = http_json(f"{base}/paper/{p['paperId']}/references?fields=contexts,intents,isInfluential,paperId"
                             f"&limit=1000", headers=hdr).get("data") or []
        except Exception as e:  # 개별 실패는 건너뛰고 기록
            print("  참고문헌 실패", rows[j]["pid"], e)
            continue
        for r in refs:
            cid = (r.get("citedPaper") or {}).get("paperId")
            if cid in by_s2:
                edges.append({"citing": rows[j]["pid"], "cited": by_s2[cid], "intents": r.get("intents"),
                              "influential": r.get("isInfluential"), "contexts": (r.get("contexts") or [])[:5]})
        done.add(rows[j]["pid"])
        if n % 50 == 0:
            print(f"  참고문헌 {n}/{len(by_s2)} 내부 엣지 {len(edges)}")
            save_partial()
        time.sleep(1.1)
    save_partial()
    return {"papers": papers, "edges": edges}


# ==============================================================
# 논문 확장 수집.
# 입력: 명령행 옵션 / 반환: 수집 파일
# ==============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=600)
    ap.add_argument("--pages", type=int, default=8, help="시드 묶음당 OpenAlex 페이지 수(200편/페이지)")
    ap.add_argument("--skip-s2", action="store_true")
    ap.add_argument("--s2-only", action="store_true", help="OpenAlex 결과를 다시 받지 않고 저장본으로 S2만 (이어받기)")
    args = ap.parse_args()
    if args.s2_only:
        rows = json.loads((PRIV / "openalex_with_abstracts.json").read_text(encoding="utf-8"))
        g = collect_s2(rows)
        (PRIV / "s2_graph.json").write_text(json.dumps({"papers": g["papers"], "edges": g["edges"]}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"S2 저장: 논문 {len(g['papers'])}, 내부 엣지 {len(g['edges'])}, "
              f"문장 있는 엣지 {sum(1 for e in g['edges'] if e['contexts'])}")
        return
    seeds, picked = collect_openalex(args.target, args.pages)
    found = fetch_foundations(seeds, 3)
    rows = to_rows(picked, "follow_up") + to_rows(found, "foundation")
    # 시드 메타데이터도 같은 형식으로 포함 (참고문헌은 OpenAlex에서 다시 받음)
    d = oa_get({"filter": "openalex:" + "|".join(s["openalex"] for s in seeds), "per-page": 50, "select": SEL})
    rows = to_rows([(0, 0, w) for w in d["results"]], "seed") + rows
    seen, uniq = set(), []
    for r in rows:
        if r["pid"] not in seen:
            seen.add(r["pid"])
            uniq.append(r)
    rows = uniq
    w2pid = {r["openalex"]: r["pid"] for r in rows}
    for r in rows:
        r["refs_internal"] = [w2pid[x] for x in r.pop("refs") if x in w2pid]
    PRIV.mkdir(parents=True, exist_ok=True)
    PUB.mkdir(parents=True, exist_ok=True)
    (PRIV / "openalex_with_abstracts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    pub = [{k: v for k, v in r.items() if k != "abstract"} for r in rows]
    (PUB / "papers.json").write_text(json.dumps(pub, ensure_ascii=False, indent=1), encoding="utf-8")
    n_e = sum(len(r["refs_internal"]) for r in rows)
    print(f"OpenAlex 저장: 논문 {len(rows)} (seed {sum(r['role']=='seed' for r in rows)}, "
          f"follow_up {sum(r['role']=='follow_up' for r in rows)}, foundation {sum(r['role']=='foundation' for r in rows)}), "
          f"내부 인용 {n_e}")
    if not args.skip_s2:
        g = collect_s2(rows)
        (PRIV / "s2_graph.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"S2 저장: 논문 {len(g['papers'])}, 내부 엣지 {len(g['edges'])}, "
              f"문장 있는 엣지 {sum(1 for e in g['edges'] if e['contexts'])}")


if __name__ == "__main__":
    main()
