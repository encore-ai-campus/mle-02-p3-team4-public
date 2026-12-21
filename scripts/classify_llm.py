"""LLM으로 인용 문장 → 관계 라벨 분류 (OpenAI, 표준 라이브러리만).

기본 입력 : data_private/s2_seed_graph.json  (시드 33편, 215 엣지, collect_papers.py 결과)
확장 데이터에 쓰려면: --input data_private/expanded/s2_graph.json
--limit으로 호출 수를 제한할 수 있다(비용 관리). 전체를 다 돌리지 않을 때는
--sample-from (rule_labels.py로 미리 CRITIQUES/CONTRASTS/OUTPERFORMS/COMPARES 후보를 추린 edge index 목록, 줄바꿈 구분
텍스트 파일)을 주면 그 edge들을 우선 분류한다. 지정 없으면 처음부터 순서대로.

출력 : <input 옆에 _labels_llm.jsonl> (기본 data_private/citation_labels_llm.jsonl)
실행 : OPENAI_API_KEY=... [OPENAI_MODEL=gpt-5.4-mini] python scripts/classify_llm.py [--input ...] [--limit 300]

라벨 정의는 LABELING_GUIDE.md 와 같다. 결과는 반드시 사람이 검수한 뒤 그래프에 넣는다.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from load_neo4j import load_env  # noqa: E402

MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.4-mini")
LABELS = ["CRITIQUES", "CONTRASTS", "OUTPERFORMS", "COMPARES", "EXTENDS", "USES", "CITES_FINDING", "BACKGROUND", "UNCLEAR_TARGET"]

SYSTEM = """You label how a CITING paper relates to a CITED paper, using only the given citation sentences.
Labels (multi-label allowed):
- CRITIQUES: citing paper states a limitation/weakness of the cited paper's method or data.
- CONTRASTS: citing paper explicitly differentiates its own approach from the cited one (no claim of being better).
- OUTPERFORMS: citing paper reports better results than the cited method.
- COMPARES: cited work is a baseline or comparison point (any outcome).
- EXTENDS: citing paper builds directly on / plugs into / modifies the cited method.
- USES: citing paper uses the cited model, retriever, dataset, code, split or loss.
- CITES_FINDING: citing paper cites a finding of the cited paper as evidence (e.g. a phenomenon).
- BACKGROUND: generic mention only.
- UNCLEAR_TARGET: the sentences do not actually refer to the cited paper (wrong attribution) or are too garbled.
A sentence that lists many papers together and criticizes the whole group counts as CRITIQUES only if the cited paper is in that group.
Return JSON: {"labels": [...], "evidence_index": <int or null>, "reason_ko": "<한국어 한 문장>"}"""


# ==============================================================
# 분류 모델에 한 번 묻는다.
# 입력: 분류할 내용 / 반환: 응답 JSON
# ==============================================================
def ask(user):
    body = {"model": MODEL, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:        # 재시도 없음. 멈추면 --skip-done 으로 이어서 실행한다
        return json.loads(json.load(r)["choices"][0]["message"]["content"])


# ==============================================================
# 인용 관계 라벨을 LLM 으로 분류한다.
# 입력: 명령행 옵션 / 반환: 라벨 파일
# ==============================================================
def main():
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data_private" / "s2_seed_graph.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help="이 횟수만큼만 LLM을 부른다 (0=제한 없음, NO_CONTEXT는 세지 않음)")
    ap.add_argument("--sample-from", default=None, help="우선 분류할 edge index 목록 파일 (줄바꿈 구분)")
    ap.add_argument("--skip-done", action="store_true", help="--out 파일에 이미 있는 edge는 다시 부르지 않음(이어서 돌리기)")
    ap.add_argument("--overwrite", action="store_true", help="--out 파일이 이미 있어도 처음부터 다시 써서 지운다(유료 결과가 사라진다)")
    args = ap.parse_args()
    out_path = Path(args.out) if args.out else Path(args.input).with_name(Path(args.input).stem + "_labels_llm.jsonl")

    g = json.loads(Path(args.input).read_text(encoding="utf-8"))
    # 확장 데이터(collect_expand.py)는 "pid", 시드 데이터(collect_papers.py)는 "arxiv"를 키로 쓴다.
    title = {(p.get("pid") or p.get("arxiv")): f'{p["title"]} ({", ".join(a[0] for a in (p.get("authors") or [])[:2])}, {p.get("year", "")})'
             for p in g["papers"]}

    order = list(range(len(g["edges"])))
    if args.sample_from:
        pri = [int(x) for x in Path(args.sample_from).read_text().split() if x.strip().isdigit()]
        order = pri + [i for i in order if i not in set(pri)]

    done = set()
    mode = "a"
    if args.skip_done and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["edge"])
    else:
        mode = "w"
        if out_path.exists() and out_path.stat().st_size and not args.overwrite:               # 유료 결과를 실수로 덮어쓰지 않는다
            raise SystemExit(f"{out_path.name} 이(가) 이미 있어 중단합니다. 이어서 하려면 --skip-done, "
                             "처음부터 다시 쓰려면 --overwrite 를 주세요.")

    n_calls = 0
    with out_path.open(mode, encoding="utf-8") as out:
        for i in order:
            if i in done:
                continue
            e = g["edges"][i]
            if not e.get("contexts"):
                res = {"labels": ["NO_CONTEXT"], "evidence_index": None, "reason_ko": "인용 문장 없음"}
            else:
                if args.limit and n_calls >= args.limit:
                    print(f"호출 상한 {args.limit}회 도달, 중단 (남은 edge는 다음에 --skip-done으로 이어서)")
                    break
                sents = "\n".join(f"[{j}] {c}" for j, c in enumerate(e["contexts"]))
                res = ask(f"CITING: {title.get(e['citing'], e['citing'])}\nCITED: {title.get(e['cited'], e['cited'])}\nSentences:\n{sents}")
                res["labels"] = [l for l in res.get("labels", []) if l in LABELS] or ["BACKGROUND"]
                n_calls += 1
            out.write(json.dumps({"edge": i, "citing": e["citing"], "cited": e["cited"], **res}, ensure_ascii=False) + "\n")
            out.flush()
            print(i, res["labels"])
    print(f"\nLLM 호출 {n_calls}회. 결과: {out_path}")


if __name__ == "__main__":
    main()
