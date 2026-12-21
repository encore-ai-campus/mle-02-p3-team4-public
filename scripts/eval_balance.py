"""평가 문항 세트 전체의 균형을 읽기 전용으로 점검한다 (API·DB 없음). 문항·gold·answer_must 는 바꾸지 않는다.

  uv run python scripts/eval_balance.py            # 표를 화면에 출력
  uv run python scripts/eval_balance.py --write    # docs/eval_balance_check_20261219.md 의 표 구간만 갱신 (해설은 손으로 쓴 부분)

홉 수는 gold 의 인용 관계(E:) 개수다(E 1개 = 1홉, 2개 = 2홉). 저자(A:)·논문(P:) gold 는 관계 경로가 아닌 조회형,
본문 청크(C:)는 본문이 있어야 풀리는 문항, gold 가 없고 WITHHELD 면 답이 없어야 하는 문항이다.
"""
import argparse
import collections
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "eval_balance_check_20261219.md"
BEGIN, END = "<!-- TABLES:BEGIN -->", "<!-- TABLES:END -->"

# (파일, 묶음 이름, 튜닝에 썼나, 헤드라인 36문항인가)
SETS = (("hybrid_eval_v1", "main 1·2홉 20", True, False), ("hybrid_eval_v2_2hop_extra", "main 2홉 20", True, False),
        ("out_of_scope_v0", "main 범위 밖 4", True, False), ("heldout_v1", "heldout 20", True, False),
        ("body_eval_v1", "본문 12", True, False), ("check_v2", "check_v2 20", False, True),
        ("eval_extra_v1", "extra 10", False, True), ("insufficient_v1", "insufficient 6", False, True),
        ("eval_3hop_v1", "3hop 5 (12-19 추가)", False, False), ("eval_extra2_v1", "extra2 15 (12-19 추가)", False, False))
TYPE_CUES = (("한계·약점", r"한계|약점|단점|문제점|비용|느리|어려움|부족"), ("비교", r"비교|대비|비해|견주|반면"),
             ("사용·구현", r"사용|쓴|썼|쓰는|구현|채택|기반|초기화|활용"), ("개선·차별", r"개선|차별|해결|달리|보완|극복"))


def load(data_dir: Path = ROOT / "data") -> list[dict]:
    """모든 문항에 set·tuned·headline 을 붙여 돌려준다."""
    rows = []
    for name, group, tuned, headline in SETS:
        for q in json.loads((data_dir / f"{name}.json").read_text(encoding="utf-8")):
            rows.append({**q, "file": name, "group": group, "tuned": tuned, "headline": headline})
    return rows


def kinds(q: dict) -> dict:
    count = collections.Counter(g.split("|")[0][:1] for g in q.get("gold") or [])
    return dict(count)


def shape(q: dict) -> str:
    """홉·조회 유형: 1홉 / 2홉 / 3홉 이상 / 저자 조회 / 논문 조회 / 본문 / 답 없음(범위 밖) / 답 없음(근거 부족)."""
    k = kinds(q)
    if q["expected_status"] == "WITHHELD":
        return "답 없음(범위 밖)" if q["id"].startswith("OOS") else "답 없음(근거 부족)"
    if k.get("C"):
        return "본문 청크"
    if k.get("E", 0) >= 3:
        return "3홉 이상"
    if k.get("E") == 2:
        return "2홉"
    if k.get("E") == 1:
        return "1홉"
    if k.get("A"):
        return "저자 조회"
    if k.get("P"):
        return "논문 조회"
    return "기타"


def relation_type(q: dict) -> str:
    """질문 문장의 단서로 추정한 관계 유형(어림값). 단서가 없으면 '기타'."""
    if not q.get("gold"):
        return "(gold 없음)"
    for name, pattern in TYPE_CUES:
        if re.search(pattern, q["question"]):
            return name
    return "기타"


def edges(q: dict) -> list[tuple]:
    out = []
    for g in q.get("gold") or []:
        if g.startswith("E:"):
            a, b = g[2:].split(">")
            out.append((a, b))
    return out


def pct(n: int, total: int) -> str:
    return f"{n} ({n / total:.0%})" if total else "0"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|",
            *["| " + " | ".join(str(c) for c in r) + " |" for r in rows]]


def references(data_dir: Path = ROOT / "data") -> set:
    """참고 답변이 있는 문항 id. 12-19 에 더한 초안 파일(헤드라인·3홉·extra2)도 센다(모두 사람 검토 전)."""
    found = set()
    for name in ("reference_answers_draft", "reference_answers_headline_draft", "reference_answers_3hop_draft", "reference_answers_extra2_draft"):
        found |= set(json.loads((data_dir / f"{name}.json").read_text(encoding="utf-8"))["references"])
    return found


def titles(data_dir: Path = ROOT / "data") -> dict:
    return {p["pid"]: p["title"] for p in json.loads((data_dir / "expanded" / "papers.json").read_text(encoding="utf-8"))}


def similar_pairs(rows: list[dict], threshold: float = 0.62) -> list[tuple]:
    """질문 문장이 비슷하거나 gold 가 같은 문항 쌍. (점수, 사유, id1, id2)"""
    found = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            same_gold = bool(a.get("gold")) and set(a["gold"]) == set(b.get("gold") or [])
            ratio = difflib.SequenceMatcher(None, a["question"], b["question"]).ratio()
            if same_gold or ratio >= threshold:
                found.append((round(ratio, 2), "gold 같음" if same_gold else "문장 비슷", a["id"], b["id"]))
    return sorted(found, reverse=True)


def concentration(rows: list[dict]) -> dict:
    """논문별로 gold 인용 관계에 등장하는 문항 수, 마지막(답) 논문별 문항 수."""
    appear, answer, edge_use = collections.defaultdict(set), collections.Counter(), collections.defaultdict(set)
    for q in rows:
        chain = edges(q)
        for a, b in chain:
            appear[a].add(q["id"])
            appear[b].add(q["id"])
            edge_use[(a, b)].add(q["id"])
        if chain:
            answer[chain[-1][1]] += 1
    return {"appear": {k: len(v) for k, v in appear.items()}, "answer": answer, "edge_use": {k: sorted(v) for k, v in edge_use.items()}}


def three_hop_candidates(rows: list[dict]) -> list[tuple]:
    """기존 gold 인용 관계(DB 에 있음을 12-19 에 확인)만 이어 붙여 만든 3홉 후보 경로 (a>b>c>d). 질문은 아직 없다."""
    graph = collections.defaultdict(set)
    for q in rows:
        for a, b in edges(q):
            graph[a].add(b)
    found = set()
    for a in graph:
        for b in graph[a]:
            for c in graph.get(b, ()):
                for d in graph.get(c, ()):
                    if len({a, b, c, d}) == 4:
                        found.add((a, b, c, d))
    return sorted(found)


def build(data_dir: Path = ROOT / "data") -> str:
    rows, refs, name_of = load(data_dir), references(data_dir), titles(data_dir)
    out = []
    shapes = ["1홉", "2홉", "3홉 이상", "저자 조회", "논문 조회", "본문 청크", "답 없음(범위 밖)", "답 없음(근거 부족)"]

    out += ["### 1. 세트별 문항 수와 모양", ""]
    body = []
    for name, group, tuned, headline in SETS:
        qs = [q for q in rows if q["file"] == name]
        c = collections.Counter(shape(q) for q in qs)
        body.append([group, len(qs), "헤드라인" if headline else ("튜닝에 씀" if tuned else "미튜닝(별도)"), *[c.get(s, 0) for s in shapes],
                     sum(q["id"] in refs for q in qs)])
    for label, qs in (("**전체**", rows), ("**헤드라인 36**", [q for q in rows if q["headline"]]), (f"**나머지 {sum(not q['headline'] for q in rows)}**", [q for q in rows if not q["headline"]])):
        c = collections.Counter(shape(q) for q in qs)
        body.append([label, len(qs), "", *[c.get(s, 0) for s in shapes], sum(q["id"] in refs for q in qs)])
    out += table(["묶음", "문항", "구분", *shapes, "참고 답안 있음(초안 포함)"], body) + [""]

    out += ["### 2. 답이 없어야 하는 문항 비율", ""]
    body = []
    for label, qs in (("전체", rows), ("헤드라인 36", [q for q in rows if q["headline"]]), ("나머지", [q for q in rows if not q["headline"]])):
        w = [q for q in qs if q["expected_status"] == "WITHHELD"]
        body.append([label, len(qs), pct(len(w), len(qs)),
                     sum(q["id"].startswith("OOS") for q in w), sum(not q["id"].startswith("OOS") for q in w)])
    out += table(["묶음", "문항", "답 없음 비율", "범위 밖", "근거 부족"], body) + [""]

    out += ["### 3. 질문 유형(문장 단서로 추정한 어림값, 답이 있는 문항만)", ""]
    types = ["한계·약점", "비교", "사용·구현", "개선·차별", "기타", "(gold 없음)"]
    body = []
    for label, qs in (("헤드라인 36", [q for q in rows if q["headline"] and q["expected_status"] == "ANSWERED"]),
                      ("나머지", [q for q in rows if not q["headline"] and q["expected_status"] == "ANSWERED"])):
        c = collections.Counter(relation_type(q) for q in qs)
        body.append([label, len(qs), *[c.get(t, 0) for t in types]])
    out += table(["묶음", "문항", *types], body) + [""]

    out += ["### 4. 정답 근거(gold) 종류", ""]
    body = []
    for label, qs in (("전체", rows), ("헤드라인 36", [q for q in rows if q["headline"]]), ("나머지", [q for q in rows if not q["headline"]])):
        total = collections.Counter()
        for q in qs:
            for k, v in kinds(q).items():
                total[k] += v
        body.append([label, total["E"], total["A"], total["P"], total["C"], sum(not q.get("gold") for q in qs)])
    out += table(["묶음", "인용 관계 E", "저자 A", "논문 P", "본문 청크 C", "gold 없는 문항"], body) + [""]

    out += ["### 5. 지금 DB에서 풀 수 없는 문항, 참고 답안이 없는 문항", ""]
    body_qs = [q for q in rows if kinds(q).get("C")]
    out += [f"- **본문 청크가 필요해 지금 못 푸는 문항:** {len(body_qs)}개 ({', '.join(q['id'] for q in body_qs)}). 본문(Chunk)이 DB에 없다(12-19 확인).", ""]
    body = []
    for name, group, tuned, headline in SETS:
        qs = [q for q in rows if q["file"] == name]
        miss = [q["id"] for q in qs if q["id"] not in refs]
        body.append([group, len(qs), len(qs) - len(miss), "있음" if not miss else "**없음**" if len(miss) == len(qs) else f"{len(miss)}개 없음"])
    out += table(["묶음", "문항", "참고 답안 있음(초안 포함)", "상태"], body) + [""]
    answered_headline = [q for q in rows if q["headline"] and q["expected_status"] == "ANSWERED"]
    out += [f"- 헤드라인 36 중 답이 있는 {len(answered_headline)}문항 가운데 참고 답안이 있는 것은 {sum(q['id'] in refs for q in answered_headline)}개 → RAGAS 정답 기반 지표·Judge 를 이 세트에는 지금 못 쓴다.", ""]

    out += ["### 6. 같은 논문·계보에 몰린 정도 (gold 인용 관계 기준, 답이 있는 문항)", ""]
    conc = concentration([q for q in rows if q["expected_status"] == "ANSWERED"])
    top = sorted(conc["appear"].items(), key=lambda kv: -kv[1])[:10]
    out += table(["논문", "pid", "등장 문항 수"], [[name_of.get(p, "?")[:48], p, n] for p, n in top]) + [""]
    answers = conc["answer"].most_common(6)
    out += ["- 마지막(답) 논문이 같은 문항 수: " + ", ".join(f"{name_of.get(p, p)[:28]} {n}" for p, n in answers), ""]
    reused = {e: ids for e, ids in conc["edge_use"].items() if len(ids) > 1}
    out += [f"- 같은 인용 관계가 둘 이상 문항의 gold 에 쓰인 경우: {len(reused)}개 / 전체 서로 다른 관계 {len(conc['edge_use'])}개"] + \
           [f"  - `{a}>{b}` ← {', '.join(ids)}" for (a, b), ids in sorted(reused.items(), key=lambda kv: -len(kv[1]))[:10]] + [""]
    hl = concentration([q for q in rows if q["headline"] and q["expected_status"] == "ANSWERED"])
    out += ["- 헤드라인 36 안에서 등장 문항이 많은 논문: " + ", ".join(f"{name_of.get(p, p)[:24]} {n}" for p, n in sorted(hl['appear'].items(), key=lambda kv: -kv[1])[:6]), ""]

    out += ["### 7. 중복이거나 거의 같은 문항 (문장 유사도 0.62 이상 또는 gold 가 같음)", ""]
    pairs = similar_pairs(rows)
    out += ["- 없음"] if not pairs else table(["유사도", "사유", "문항 A", "문항 B"], [list(p) for p in pairs[:15]])
    out += [""]
    out += ["### 8. 3홉 이상 문항이 없다: gold 관계만 이어 붙여 만든 3홉 후보 (질문은 없음, 제안용)", ""]
    chains = three_hop_candidates(rows)
    shown = [c for c in chains][:12]
    out += [f"- 후보 {len(chains)}개 중 앞 {len(shown)}개. 모든 연결이 이미 DB에서 확인된 gold 인용 관계다.", ""]
    out += [f"  - " + " → ".join(name_of.get(p, p)[:22] for p in c) for c in shown] + [""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help=f"{DOC.name} 의 표 구간을 갱신한다")
    args = ap.parse_args(argv)
    text = build()
    if not args.write:
        print(text)
        return 0
    doc = DOC.read_text(encoding="utf-8")
    if BEGIN not in doc or END not in doc:
        raise SystemExit(f"{DOC.name} 에 {BEGIN} / {END} 표시가 없습니다.")
    head, rest = doc.split(BEGIN, 1)
    DOC.write_text(head + BEGIN + "\n" + text + "\n" + END + rest.split(END, 1)[1], encoding="utf-8")
    print(f"갱신: {DOC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
