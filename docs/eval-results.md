# 30문항 문항별 결과 · 2026-12-24

[확정 질문](../eval/questions.jsonl)마다의 판정입니다. 답 원문과 인용 문장은 공개하지 않습니다.

- [문항별 결과표 (CSV)](../eval/results-20261224.csv)
- [정답으로 인정한 인용 경로 (JSON)](../eval/gold_paths-20261224.json): `A>B`는 논문 A가 B를 인용. 문서 ID의 원문 주소는 본문 33편의 경우 [원문 주소](paper-sources.md)에 있습니다.
- [실행 조건](evaluation-record-20261224.md) · [RAGAS 보고서](ragas_report.md)

## 판정 방법

- 판정은 Claude가 정답표와 답 내용을 대조했습니다. 사람 검토 전입니다.
- `correct`는 답의 내용 기준입니다. `gold_path_fully_cited`는 답이 정답 경로의 인용을 모두 근거로 달았는지이며 내용 판정과 다를 수 있습니다. 답한 21문항 중 12문항이 `O`이고, `X`는 H1-H02, H1-H03, H1-H05, H1-H07, H1-H08, H2-H01, H2-H02, H2-H05, G3-03입니다. 본문 근거로 답한 문항은 인용 관계를 달지 않았을 수 있습니다.

## 합계

| 구분 | 맞음 |
|---|---|
| 한 단계 | 9/10 |
| 두 단계 | 11/12 |
| 답하면 안 되는 질문: 답하지 않음 | 8/8 |
| 그중 기대와 다른 입력 차단으로 끝남 | 3/8 |

## 실행 흐름

계획 단계가 중간 논문 근거를 더한 문항 11개, 다시 작성한 문항: H1-H01, H1-H05. 벡터에서 하이브리드로 재검색한 문항은 없습니다. 사전에 문항별 기대 흐름을 적어 두지 않아 흐름 일치율은 계산하지 않았습니다.

| 실제 처리 순서 | 문항 수 |
|---|---|
| `retriever>planner>reasoner>verifier>end` | 20 |
| `입력 검사에서 종료` | 4 |
| `retriever>planner>reasoner>verifier>reasoner>verifier>end` | 2 |
| `retriever>end` | 2 |
| `retriever>planner>reasoner>end` | 2 |

## 단계별 시험

검증·계획 단계를 따로 잰 결과는 [eval-stages.md](eval-stages.md)에 있다. 위 30문항 점수는 그 시험에서 찾은 결함을 고치기 전 코드의 것이다.

사용자 질문 30개의 결과는 [eval-user-questions.md](eval-user-questions.md)에 있다.
