# 평가 실행 조건 기록 · 2026-12-24

README의 "30문항 최종 실행"과 RAGAS 값을 낸 조건입니다. 이 값은 이후에 넣은 **인용 방향 검사**(답이 인용 방향을 뒤집으면 다시 쓰게 하고, 그래도 틀리면 보류)와 화면 이름표 삭제 **전의 코드**로 쟀습니다. 저장한 답 27개를 전체 인용 관계와 대조했을 때 새 검사에 걸린 것은 없었고, 30문항을 다시 실행하지는 않았습니다. 값은 SHA-256의 앞 16자리입니다. 답 원문과 근거 원문은 공개하지 않습니다. 정답 인용 경로와 문항별 판정은 [문항별 결과](eval-results.md)에 있습니다.

## 입력

| 항목 | 값 |
|---|---|
| 질문 30개 (공개) `data/evaluation_questions_v1.json`, 측정 당시 (이후 설명 문구만 수정) | `d2cab8ae82b5e43d` |
| 정답·기대 근거가 든 질문 파일 (비공개) | `f818601979bb19c6` |
| RAGAS 채점 입력 (비공개) | `1c761de916992f5f` |

## 설정

- 답·검증·재순위·안전 검사: `gpt-6-luna` (안전 검사 `reasoning_effort=low`), 임베딩: `text-embedding-3-small`
- 로컬 Neo4j: 논문 744편, 본문 33편 2,051청크. 읽기 전용으로 실행
- 질의응답은 문항당 1회이며 문항을 다시 실행하지 않음. RAGAS 채점 호출에는 연결 오류 재시도 2회, 형식 오류 재시도 1회 설정이 있음([채점 코드](../scripts/ragas_eval.py))
- 채점: 로컬 `gemma-4-12b`, RAGAS 0.4.4, 동시 요청 2개

## 코드

| 파일 | 값 |
|---|---|
| `src/lineage/app.py` | `0b355b112fb45093` |
| `src/lineage/workflow.py` | `b6ba123de0e102a2` |
| `src/lineage/agents.py` | `98d3525037ad4beb` |
| `src/lineage/planner.py` | `94f4c9a313eae2d1` |
| `src/lineage/search.py` | `533e8b1c94f0c5b0` |
| `src/lineage/graph.py` | `62484f104ec3c454` |
| `src/lineage/evidence.py` | `39aea25b4c121579` |
| `src/lineage/answer.py` | `f20893e5daf7f2c1` |
| `src/lineage/verify.py` | `f144240fcec838e5` |
| `src/lineage/llm.py` | `bce5b6c233eba5c1` |
| `src/lineage/config.py` | `4bab16e9a040905c` |
| `src/lineage/guardrails.py` | `b0939eae98c7fc8b` |
| `guardrails_config/chat/config.yml` | `b212bf6f736f5966` |
| `guardrails_config/chat/prompts.yml` | `9277563ffa5177fd` |
| `guardrails_config/documents/config.yml` | `fb9c982529317034` |

측정한 작업 폴더에는 공개하지 않은 실험 모듈이 더 있지만 질문 처리 경로(`lineage.app.run_question`)는 가져오지 않습니다. 화면·로그 파일(`streamlit_app`, `query_log`, `resilience` 등)은 공개본과 다를 수 있습니다.
