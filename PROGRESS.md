# Paper Lineage GraphRAG · 4팀 공개 진행일지

[프로젝트 소개](README.md) · [공개 데모](https://encore-ai-campus.github.io/mle-02-p3-team4-public/) · [실행 전 확인](docs/reproduction-and-pilot.md)

공개본에는 코드·합성 사례·공개 가능한 집계만 포함합니다. 아래 완료 체크는 해당 작업을 확인했다는 뜻이며, 합성 시연이나 과거 집계를 최신 실시간 성능으로 간주하지 않습니다.

## 할 일

### M1 데이터 · 평가셋

- [x] M1 공개 합성 데이터와 실제 평가 자료의 배포 범위를 [문서화](README.md#release).
- [x] M1 개정 평가 파일의 문항 ID·제외 사유에 따른 상태·실행 입력 형식을 [오프라인에서 점검](docs/offline-validation-20261222.md#평가셋-입력-검증).
- [ ] M1 승인된 최종 평가셋의 질문 ID·유형·정답 근거와 보류 사유를 확인.

### M2 하이브리드 인덱싱

- [x] M2 [검색 코드](src/lineage/search.py)와 벡터·하이브리드 비교 기준을 공개.
- [x] M2 격리 로컬 본문 33편에서 동일 질문 12개로 단어·벡터·결합 검색을 실행하고 [근거 적중 결과와 한계](docs/offline-validation-20261222.md#본문-검색-동일-문항에서-세-방식-비교)를 기록.
- [ ] M2 격리 데이터의 벡터 인덱스와 최신 버전의 검색 기준선을 확인.

### M3 검색 경로 · Multi-hop

- [x] M3 [공개 합성 화면](docs/index.html)에서 방향이 있는 2홉 경로와 두 합성 근거를 표시.
- [x] M3 격리 로컬 메인 화면에서 대표 실제 2홉 경로를 실행하고 [각 홉의 원문·구절·공개 판본](README.md#local-citation-check)을 대조.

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

### 12/22

- 격리 로컬 메인 화면에서 방향이 맞는 실제 2홉과 연결별 구절 두 개를 확인했고, 공개 PDF 판본과 쪽을 각각 대조했습니다 (M3).
- 직접 인용 관계는 있지만 저장 구절이 없을 때 다른 경로로 대체하지 않도록 수정했습니다. 로컬 본문 키워드 검색도 별도로 확인했습니다. 유료 생성·벡터 검색·RAGAS·실시간 Guardrails·Langfuse 실측은 이번 확인 범위가 아닙니다.
- [디버깅 기록](README.md#디버깅-검색-순위-실패와-인용-근거-누락)을 추가했습니다. 이전 실험 수치와 이번 로컬 검증을 구분합니다.

### 12/21

- 공개 브라우저 시연에 질문 입력과 가상 논문 경로 표시를 반영했습니다.
- 공개 범위 안에서 M1~M8 할 일과 미검증 항목을 구분했습니다. 실제 평가 원본이나 접속 정보는 추가하지 않았습니다.
