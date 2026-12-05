# 팀 변경 동기화와 내부 수치 검증 수정

## 팀 원본 반영 (Agent 수정과 별도)

- 시작 브랜치: `feat/agent-harness`, HEAD `3277cf9e2a0582a315fe54dbff17426a174f2b9f`.
- origin: `HongJC-PortFolio/FinQA`, upstream: `reangma/finQA`.
- 실제 fetch로 확인한 upstream/main: `a33611f4bb51f9a8159bcd3c39e4061a98ef2c43`.
- 공통 조상: `9b4095eff9fab40126516398e35c266fee5faba3`.

팀 변경 11개 파일은 공통 조상 대비 현재 브랜치의 같은 파일에 변경이 없는지 확인하고,
`git apply --check` 통과 후 upstream diff를 적용했다. 변경 11개 파일 모두 upstream blob과
바이트가 같음을 확인했다. merge/reset/commit 없이 작업 트리에 반영했으며 Git 계보는 바뀌지 않았다.

반영 목록: `.gitattributes`, `README.md`, `data_processed/eval_questions.jsonl`,
`eval_answers.jsonl`, `manifest.json`, `unans_review.csv`, `docs/decisions.md`,
`docs/discussions.md`, `scoring/score.py`, `scoring/test_score.py`, `scripts/drop_excluded.py`.
팀 scorer/전처리를 재작성하거나 실행하여 데이터를 재생성하지 않았다. 기존 prepare_data.py는 그대로다.

입력 검증은 Agent 실행과 별도 프로세스에서 수행했다. 실제 질문/정답 JSONL 내용은 파싱하지 않고
바이트 해시와 행 수를 검사했다. 5개 출력 해시 모두 manifest와 일치한다.

| 파일 | 행 수 | SHA-256 |
|---|---:|---|
| eval_questions.jsonl | 92 | f03bf0b12c542bb07c151deb6e8f5abb3c49bde63eed5127ab35492c2b387479 |
| eval_answers.jsonl | 92 | 4ef7b1088093facd9f249616e99de75bb9bfdf2c1246a16f555c76de112e817f |
| dev_questions.jsonl | 30 | 9889d4fbdf4bff92177b5ba7f35b2aa20c3063a558f5da23549d2b88aca0e6a0 |
| dev_answers.jsonl | 30 | 23a9ba22fced4d8506744addfb2807dfd8719077583128056f9ef89252fe6d6b |

팀 manifest는 40/40/12, 평가 ID 92개, 정보 부족 원본 유형 단일 4/다단계 8을 기록한다.
제외 ID는 E003/E056/E057/E089/E030/E053/E079/E086이며 재번호화하지 않는다.
Dev 두 파일은 HEAD와도 바이트가 같다. 검색 실험 코드는 변경하지 않았다.
dev_unans_questions/answers 파일은 upstream에도 없으며 D06은 아직 구현되지 않았다.
Q09 반영이 완료되어도 D06 생성이 완료된 것은 아니다.

## 최신 합의와 구현 차이

- 공식 scorer는 1% 상대오차, is_percent에서만 배율 후보, 사람 답 예외,
  correct_exact 건수, 오거절과 failed 분리를 구현한다. 내부 검증에서 import하지 않는다.
- 문서의 사람 답 '정확 일치'는 실제 scorer에서 `math.isclose(rel_tol=1e-9, abs_tol=1e-12)`다.
  원본 구현을 그대로 보존했으며 이번 내부 검증의 기준으로 재사용하지 않는다.
- 팀 scorer 테스트 주석은 D04의 사람 답 차이 12개가 모든 문항의 배율 변환을 허용한 수치이며,
  is_percent 규칙을 적용하면 13개라고 설명한다. 실제 정답 파싱으로 재확인하지 않았다.
- D04의 '소수점 둘째 자리'는 예시이며 고정 자릿수 합의가 아니다. 이번 요청의 프롬프트
  변경 금지 및 기존 정밀도 보존 조건에 따라 프롬프트와 반올림 정책을 바꾸지 않았다.
- discussions.md의 context 8192/180초 등 Q07 제안은 확정 D항목으로 간주하지 않았다.

## 내부 수치 비교 수정

기존 `same_number`는 `Decimal(str(left)) == Decimal(str(right))`를 사용했다.
원본 리터럴 대조에는 적합하지만 최종 계산 답에도 재사용하여 float 연산의 표현 잔차를
실제 불일치로 판정했다. `328.4 - 326.5`와 `1.9`의 차이는 약 2.26e-14다.

`numbers.same_calculated_number`를 추가하고 `check_inputs`의 최종 **계산** 답 비교에만 적용했다.

1. 기존 same_number 정확 비교가 성공하면 그대로 일치.
2. 다르면 두 값이 모두 유한 float이며 비정수값일 때만 아래 두 조건을 **동시에** 확인.
   - `math.isclose(left, right, rel_tol=1e-12, abs_tol=0)`
   - `math.isclose(left, right, rel_tol=0, abs_tol=1e-12)`
3. int, 정수값 float, 0, 문자열/yes-no, bool, 비유한 값에는 이 허용 폭을 적용하지 않음.

상대 기준은 일반적인 이중 정밀도 표현 잔차만 좁게 허용하고, 절대 상한은 큰 값에서 상대
허용 폭이 커져 유의미한 차이를 받아들이지 않도록 제한한다. 두 조건의 OR가 아니라 AND다.
0 근처 절대 허용 바닥을 두지 않아 1e-15 같은 실제 작은 값을 0과 같다고 하지 않는다.
원본 근거/직접 조회는 정확 비교를 유지한다. 정수의 float 변환, 반올림, 배율 변환은 없다.

이는 보수적인 최종 표현 비교이며 모든 계산의 수치 안정성을 인증하는 알고리즘은 아니다.
큰 값의 한 ULP가 1e-12보다 크거나, 상쇄 후 0 근처 잔차가 생기거나, 정수로 표현된 최종 답과
잔차가 있는 float를 비교하면 계속 불일치할 수 있다. 반대로 매우 미세한 실제 차이와 표현
오차를 값 두 개만으로 완벽히 구분할 수는 없다. 허용 폭을 넓히거나 연산 오차 전파를 도입하지 않았다.

변경한 Agent 코드는 `agents/tools/numbers.py`, `agents/tools/check_inputs.py`뿐이다.
도구 문서와 `tests/test_numeric_consistency.py`를 추가/갱신했다.
기존 전략, 프롬프트, 모델 설정, 검색, 수정 예산, 측정 구조 및 출력 정규화를 유지했다.

## CPU 검증

신규 테스트 명령:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_numeric_consistency.py -v
```

기존 회귀는 `docs/output_stabilization.md`의 감사 훅/필터 명령을 사용하되
신규 구분을 `test_numeric_consistency.`로 바꾸고 Phase 1 테스트는 기존 회귀에 포함했다.

- 기존 Agent/도구/출력 정규화 등 203개 통과, 실패 0.
- 신규 수치 비교 10개 통과, 실패 0.
- 팀 scorer 합성·파일형식 테스트 16개 통과, 실패 0 (별도 프로세스).
- 기존 제외 3개: eval roundtrip, dev 정답을 읽는 두 검색 회귀. 기존 테스트 코드는 수정하지 않음.
- scorer의 `RealData.test_D04_numbers`, `test_always_refusing`, `test_gold_predictions_score_100`
  3개는 실제 eval 정답을 읽으므로 실행 필터로 제외. 팀 테스트 코드는 그대로 보존.
- Runner 테스트 16개는 작업 중단 조건에 따라 실행하지 않음.

scorer 분리 실행은 `unittest.defaultTestLoader.discover('scoring')` 결과를 펼쳐
ID에 `.RealData.`가 없는 테스트만 실행했다. 실제 데이터 접근은 회귀와 동일한 감사 훅으로 차단했다.
합성 테스트는 0/근처 값, 큰 정수, NaN/Infinity, 배율/반올림 차이, B의 불필요한 수정 방지,
실제 오류의 1회 수정, M의 원래 계산 결과/콜백 보존을 확인한다.

## Runner/GPU 후속 사항

기존 Runner 미추적 4개 파일의 수정 전후 SHA-256을 대조해 그대로임을 확인했다.
Runner는 이제 실제 92문항 manifest를 기준으로 검증할 수 있다. 다만 미완성 Runner export는
`run.result` 구조이고 공식 scorer는 flat 또는 한 겹 result만 받는다. Phase 2 승인 후
조건×반복별 qid 유일 파일 및 기존 scorer 입력형식 연결이 필요하다. 이번에는 수정하지 않았다.

Colab T4에서 기존 파일럿을 재실행하여 불필요한 answer_mismatch/repair가 사라지는지 확인해야 한다.
연도/항목/단위의 의미적 선택 오류는 이번 수정 대상이 아니다. 실제 GPU/모델 다운로드,
공식 전체 채점, commit/push는 수행하지 않았다. 작업 완료 후 사용자 승인을 기다린다.
