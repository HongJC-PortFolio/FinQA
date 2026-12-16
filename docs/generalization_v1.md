# generalization_v1: 독립 일반화 평가용 신규 200문항

기존 공식 평가 92문항(`data_processed/eval_*`)을 대체하지 않는 별도 평가 세트이다. 생성 후 동결했으며, 파일을 고치거나 문항을 바꾸지 않는다.

## 구성

| 항목 | 값 |
|---|---|
| 원본 | czyssrs/FinQA `0f16e2867befa6840783e58be38c9efb9229d742`, `dataset/dev.json` (SHA256 `a847fb7e…deee51`, MIT) |
| 문항 | 단일 연산 100 + 복합 연산 100 (정보 부족 문항 없음) |
| qid | G001–G200 |
| 누적 블록 | 50 → 100 → 150 → 200. 블록마다 단일 25 + 복합 25. 작은 세트는 큰 세트에 포함된다 |
| 시드 | 42 (`42-generalization_v1-single`, `-multi`, `-block1..4`) |

## 파일 (`data_processed/generalization_v1/`)

- `questions.jsonl`: 모델 입력. 키는 `qid, question, text, table`뿐이며 기존 `QuestionInput`과 같다.
- `answers.jsonl`: 정답. 기존 `dev_answers.jsonl`과 같은 형식이라 `scoring/score.py --answers`에 그대로 쓴다. 추론 경로에서는 읽지 않는다.
- `cumulative_blocks.json`: 블록별 qid와 누적 50/100/150/200 qid 목록.
- `selection_audit.json`: 후보·제외 집계, 선택 다양성, 유형별 선택 순서(qid).
- `manifest.json`: 원본·시드·알고리즘·기존 사용 문항 참조·제외 수·qid↔FinQA ID·출력 SHA256.

## 선정 절차

1. dev.json 전체(883)를 FinQA ID 순으로 정렬한다.
2. 기존 사용 문항(공식 평가 92, 개발 30, dev 정보 부족 후보 검토 80, 평가 정보 부족 원본 20; 합집합 210)과 겹치는 문항을 뺀다. 순서는 FinQA ID → 정규화 질문 → 본문·표 → 페이지 → 문서(회사/연도)이다. 같은 회사의 다른 연도 보고서는 빼지 않는다.
3. `prepare_data.label_consistent`를 통과하지 못한 문항과 세트 안 중복(같은 질문 + 같은 본문·표)을 뺀다.
4. 유형별(steps==1 단일, 2 이상 복합)로 시드 42로 섞는다. 단일·복합을 번갈아 고르되, 이미 고른 같은 문서·페이지가 적은 후보를 먼저 고른다. 문항 내용은 보지 않는다.
5. 유형별 선택 순서 1–25, 26–50, 51–75, 76–100이 블록 1–4가 된다. 블록 안 순서는 섞어서 qid를 붙인다.

기존 사용 문항은 기존 manifest의 ID 목록, dev_unans 선정 절차의 재현, `reports/unanswerable_review.md`의 FinQA ID 문자열로만 확인한다. 기존 정답 파일과 test split은 읽지 않는다.

## 알려진 한계

- dev 후보에는 문서가 118개뿐이라 200문항 전체에서 문서 중복을 없앨 수 없다. 최대 문서당 2문항, 페이지당 2문항이다.
- test split 원본에서 온 기존 사용 문항과는 질문 문자열과 본문·표를 비교하지 않았다. ID·페이지·문서 식별자로만 비교했다.
- manifest나 문서에 ID로 남지 않은 비공식 사용 여부는 확인할 수 없다.

## 재현

```
git clone https://github.com/czyssrs/FinQA.git FinQA && git -C FinQA checkout 0f16e28
python scripts/make_generalization_v1.py --finqa_dir FinQA --verify
```

`--verify`는 다시 만든 결과를 저장된 파일과 바이트 단위로 비교한다(manifest의 `git_commit`만 비교에서 뺀다). `--verify` 없이 실행하면 파일이 이미 있으므로 멈춘다.
