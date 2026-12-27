# Task 보드 · 필수 미션 8개

담당자: kimgomja (1인 팀) · 2026-12-27 정리. 작업이 끝난 뒤 산출물을 모아 적은 표이며, 착수 시점에 만든 일정 보드는 아닙니다.

| # | 미션 | 담당 | 완료 조건 | 상태 | 산출물 | 남은 한계 |
|---|---|---|---|---|---|---|
| 1 | 데이터·평가셋 | kimgomja | 출처·이용 조건, 문서 ID→원문 URL, 일반·multi-hop·근거 부족 질문 | 완료 | [데이터·출처](../README.md#5-데이터전처리그래프-구조) · [원문 주소](paper-sources.md) · [질문 108개](question-set-v4.md) | 원문·인용 문장은 재배포하지 않음 |
| 2 | 전처리·하이브리드 인덱싱 | kimgomja | 청킹 기준과 전후 문서 수, 벡터+그래프 색인, 원문 연결, 기준선 비교 | 완료 | [데이터·전처리](../README.md#5-데이터전처리그래프-구조) · [벡터 검색만과 비교](../README.md#9-검색-품질-평가와-결과) | 기준선 비교는 12/24 값, 그래프만의 효과는 분리하지 않음 |
| 3 | 경로 판단·multi-hop | kimgomja | LangGraph 안에서 경로 선택, 그래프 관계와 원문 근거 연결 | 완료 | [경로 시험](path-tests.md) · [workflow.py](../src/lineage/workflow.py) | 여러 단계 질문 9/14 |
| 4 | 근거 검증·응답 제한 | kimgomja | 주장↔근거 대조, 출처 표시, 부족 시 재검색 또는 보류, 정상·실패 사례 | 완료 | [근거와 검증](evidence-and-validation.md) · [verify.py](../src/lineage/verify.py) | 판정은 모델이 하며 틀릴 수 있음 |
| 5 | RAGAS | kimgomja | Faithfulness·Answer Relevancy, 설정 고정, 표본 수·결과·대표 오류 | 완료 | [점수 요약](eval-v4-20261227.md) · [RAGAS 보고서](ragas_report.md) | Faithfulness 0.84(12/27), Answer Relevancy는 12/24 값 |
| 6 | NeMo Guardrails | kimgomja | 입력·출력 정책, 정상·무관·위험 시나리오, 오탐·누락 기록 | 완료 | [Guardrails 명세](guardrails-spec.md) · [점수 요약](eval-v4-20261227.md) | 문서 지시문 검사 3건은 12/27에 다시 재지 않음 |
| 7 | Supervisor·trajectory | kimgomja | 역할·분기·종료, Langfuse trace, 실패 원인과 수정 전후 | 완료 | [trajectory 리포트](trajectory-report.md) | Langfuse 화면 캡처 없음 |
| 8 | Streamlit·재현 | kimgomja | 경로·근거·답/보류 표시, README, 4종 시연 | 완료 | [설치·실행](../README.md#10-공개-데모--설치실행--ui-사용법) · [시연 절차](demo-runbook.md) | 실제 데이터 화면은 비공개 DB가 필요 |
