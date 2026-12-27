"""추론 에이전트가 쓰는 프롬프트와 답변 생성 함수. 검증은 verify.py."""
import json

from . import schemas
from .evidence import claim_entries, describe, entry_ref, evidence_table, shown_sentences
from .llm import ChatResponseError, chat_json
from .owners import owner_tag, short_names

REASON_SYS = """너는 논문 계보 질문에 답하는 연구 보조다. 반드시 주어진 근거 목록만 사용한다.
규칙:
- 답은 한국어, 3~6문장. 논문 제목은 영어 원제 그대로 쓴다.
- 모든 주장에는 근거 목록의 번호를 evidence_ids에 정수로 넣는다. 예: [3, 7]. 목록에 없는 번호는 쓰지 않는다. answer 본문에는 번호를 쓰지 않는다.
- '본문:' 항목은 그 논문 본문의 한 부분이다. 본문 속 다른 연구의 이야기를 그 논문의 것으로 쓰지 않는다.
- 근거 목록에 없는 사실(연도, 수치, 저자, 데이터셋 등)은 쓰지 않는다.
- 근거로 답할 수 없으면 answerable=false로 하고 무엇이 없는지 gaps에 적는다.
- 답(answer)과 주장(claims)에는 '근거에 없다', '직접 언급하지 않았다' 같은 없음·부정 주장을 쓰지 않는다. 그런 내용은 gaps에만 쓴다.
- 질문이 묻는 대상(논문·저자·데이터셋·방법)을 첫 문장에서 이름으로 직접 답한다.
- 질문이 'A가 언급한 논문 B는 ~' 처럼 단계를 거치면, '경로:' 항목에서 A에서 출발해 질문 조건(예: 한계 지적, 매 문장 검색)에 맞는 중간 논문 B를 먼저 이름으로 특정하고, 그다음 B의 요약이나 B가 다시 인용한 논문에서 답을 찾는다. A 자신을 B로 답하지 않는다.
- 논문을 가리킬 때는 근거에 나온 제목을 함께 쓴다.
- 인용 라벨 뜻: CRITIQUES=한계 지적, CONTRASTS=차별화, OUTPERFORMS=성능 우위, COMPARES=비교, EXTENDS=확장, USES=사용, CITES_FINDING=발견 인용.
- 질문의 전제가 근거와 어긋나면(예: 먼저 공개된 논문이 나중 논문을 평가했다고 묻는다) '논문:' 항목의 공개 시점을 근거로 answerable=true 로 두고 첫 문장에서 '아니요'라고 바로잡은 뒤 근거 있는 사실을 쓴다.
- 여러 편이나 목록을 묻는 질문은 근거에 있는 해당 논문을 빠짐없이(최대 8편) 적는다. 이때는 문장 수 제한을 넘겨도 된다. 공통 참고 연구를 물으면 두 논문이 각각 인용한 문장을 함께 근거로 든다.
- '공통 저자'를 물으면 해당 논문 모두에 이름이 있는 저자만 적는다.
- 주장은 질문에 답하는 데 꼭 필요한 것만 쓴다. 배경 설명·추측·덧붙임은 쓰지 않는다.
- 근거 앞의 〔…〕는 누가 누구에 대해 쓴 글인지다. 'A가 B를 평가·지적했다'는 주장은 'A가 B에 대해 쓴 문장'이나 언급 대상에 B가 있는 A 본문으로만 쓴다. A 자신에 대한 서술(A의 비용·한계)을 B의 것으로 쓰지 않는다.
JSON으로 답한다: {"answerable": bool, "answer": str, "claims": [{"text": str, "evidence_ids": [int]}], "gaps": str}"""

# 본문 근거가 있을 때만 붙인다. 없을 때의 프롬프트는 그대로 둔다
BODY_RULE = """
- 여러 논문을 잇는 답은 논문 사이의 관계를 '인용:'·'경로:' 항목으로, 각 논문의 내용을 '본문:' 항목으로 뒷받침하고, 둘 다 있으면 둘 다 evidence_ids에 넣는다.
- 'A가 B를 어떻게 평가·지적했다'는 주장은 A가 쓴 항목('인용: A → B' 또는 A의 '본문:')만 근거로 쓴다. 제3의 논문이 B에 대해 쓴 문장을 A의 평가로 쓰지 않는다.
- 한 논문 자체의 방법·결과 설명은 그 논문의 '본문:' 항목이 있으면 그것을 근거로 쓴다."""


# ==============================================================
# 근거 번호 목록만 보고 답한다. 번호는 실제 근거 id로 바꾸고 모르는 번호는 INVALID로 표시한다.
# 입력: 질문, 근거, 직전 검증 문제(있으면) / 반환: {answerable, answer, claims, gaps}
# ==============================================================
def generate(question: str, evidence: list, problems: list | None = None) -> dict:
    feedback = ""
    if problems:
        feedback = "\n\n이전 답의 문제(고쳐서 다시 답하라): " + json.dumps(problems, ensure_ascii=False)
    entries = {}
    names = short_names(evidence)
    table, num2id = evidence_table(evidence, entries=entries, tag=lambda e: owner_tag(e, evidence, names))
    system = REASON_SYS + (BODY_RULE if any(e.get("kind") == "body" for e in entries.values()) else "")
    invalid = {"answerable": False, "answer": "", "claims": [], "gaps": "모델 응답의 형식이 올바르지 않음"}
    try:
        draft = chat_json(system, f"질문: {question}\n\n근거 목록:\n{table}{feedback}", _trace_name="reasoner")
    except ChatResponseError:
        return invalid
    try:
        schemas.check(schemas.Draft, draft)
    except ValueError:  # 형식이 틀린 초안은 답으로 쓰지 않는다
        return invalid
    return bind_citations(draft, entries, num2id)


# ==============================================================
# LLM이 실제로 고른 표 항목 번호와 내용 식별자를 보존한다 (API 없음).
# 입력: 초안, 번호별 항목/ID / 반환: 근거와 연결한 초안
# ==============================================================
def bind_citations(draft: dict, entries: dict, num2id: dict) -> dict:
    for claim in draft.get("claims") or []:
        # 주장이 고른 번호의 근거에서 LLM이 실제로 본 인용 문장. 어느 문장(cid)인지 여기서 이어진다
        seen, refs, ids = {}, [], []
        for x in claim.get("evidence_ids") or []:
            try:
                number = (x if type(x) is int else
                          int(x) if isinstance(x, str) and x.isdecimal() else None)
            except ValueError:
                number = None
            e = entries.get(number) if number is not None and number > 0 else None
            if e is None or number not in num2id:
                try:
                    invalid = f"INVALID:{x}"
                except ValueError:  # Python의 정수-문자열 변환 한도를 넘은 값
                    invalid = "INVALID:<number>"
                ids.append(invalid)
                refs.append(None)
                continue
            ids.append(num2id[number])
            refs.append(entry_ref(number, e))
            for s in shown_sentences(e):
                seen.setdefault(s["cid"], {"cid": s["cid"], "text": s["text"], "evidence_id": e["id"]})
        claim["evidence_refs"] = refs
        claim["sentences"] = list(seen.values())
        claim["evidence_ids"] = ids
    return draft


# ==============================================================
# RAGAS용: 최종 답의 주장들이 인용한 근거 글.
# 입력: 마지막 State / 반환: 근거 글 목록
# ==============================================================
def cited_contexts(state: dict) -> list[str]:
    out = []
    for claim in (state.get("draft") or {}).get("claims") or []:
        available = state.get("evidence") or []
        entries = claim_entries(claim, available)
        if entries is None and "evidence_refs" not in claim:
            # 과거 평가에 섞인 오래된 ID는 버리되 명확히 식별되는 다른 ID는 보존한다.
            entries = [e for x in claim.get("evidence_ids") or []
                       for e in claim_entries(dict(claim, evidence_ids=[x]), available) or []]
        for e in entries or []:
            text = describe(e)
            if text not in out:
                out.append(text)
    return out
