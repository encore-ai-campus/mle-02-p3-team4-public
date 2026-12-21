# Paper Lineage GraphRAG · 4팀 공개 진행일지

[프로젝트 소개](README.md) · [공개 데모](https://encore-ai-campus.github.io/mle-02-p3-team4-public/) · [실행 전 확인](docs/reproduction-and-pilot.md)

공개본에는 코드·합성 사례·공개 가능한 집계만 포함합니다. 아래 완료 체크는 해당 작업을 확인했다는 뜻이며, 합성 시연이나 과거 집계를 최신 실시간 성능으로 간주하지 않습니다.

## 할 일

### M1 데이터 · 평가셋

- [x] M1 공개 합성 데이터와 실제 평가 자료의 배포 범위를 [문서화](README.md#release).
- [ ] M1 승인된 최종 평가셋의 질문 ID·유형·정답 근거와 보류 사유를 확인.

### M2 하이브리드 인덱싱

- [x] M2 [검색 코드](src/lineage/search.py)와 벡터·하이브리드 비교 기준을 공개.
- [ ] M2 격리 데이터의 벡터 인덱스와 최신 버전의 검색 기준선을 확인.

### M3 검색 경로 · Multi-hop

- [x] M3 [공개 합성 화면](docs/index.html)에서 방향이 있는 2홉 경로와 두 합성 근거를 표시.
- [ ] M3 최신 앱의 실제 경로에서 각 홉의 원문·구절·판본을 대조.

### M4 근거 검증 · 보류

- [x] M4 [근거 검증 코드](src/lineage/verify.py)와 [근거·보류 기준](docs/evidence-and-validation.md)을 공개.
- [ ] M4 최신 버전의 실제 답변에서 정확한 근거 인용과 근거 부족·충돌 보류를 검증.

### M5 RAGAS

- [x] M5 [과거 RAGAS 집계](README.md#evaluation)와 답변 채점·보류 범위를 분리해 문서화.
- [ ] M5 같은 최신 코드·데이터로 Faithfulness와 Answer Relevancy를 측정하고 채점·보류 분모를 기록.

### M6 Guardrails

- [x] M6 [안전 검사 코드](src/lineage/guardrails.py)와 검사 불가·범위 밖 구분을 공개.
- [ ] M6 최신 정책의 정상·범위 밖·위험 사례에서 입력·출력 레일 판정과 오탐·미탐을 기록.

### M7 Supervisor · Langfuse

- [x] M7 [워크플로](src/lineage/workflow.py)와 [추적 코드](src/lineage/tracing.py)를 공개.
- [ ] M7 최신 버전의 실제 요청에서 실패와 수정 후 경로의 Langfuse 추적을 확인.

### M8 Streamlit · README

- [x] M8 [Streamlit 합성 데모](demo.py)와 [실행 안내](README.md#demo)를 공개.
- [ ] M8 최신 앱의 정상·다단계·근거 부족·안전 시연과 공식 제출 링크를 확인.

## 산출물

공개 자료만 연결합니다. 실제 평가 질문·실행 결과 원본·실행 추적 로그는 공개본에 포함하지 않습니다.

- 합성 데모 질문 및 예시: docs/index.html
- 재현 가능한 공개 오프라인 검사: scripts/test_portfolio_offline.py
- 과거 RAGAS 요약: README.md#evaluation
- Guardrails 구현 코드: src/lineage/guardrails.py
- 출처·근거 검증 기준: docs/evidence-and-validation.md

## 일지

### 12/21

- 공개 브라우저 시연에 질문 입력과 가상 논문 경로 표시를 반영했습니다.
- 공개 범위 안에서 M1~M8 할 일과 미검증 항목을 구분했습니다. 실제 평가 원본이나 접속 정보는 추가하지 않았습니다.
