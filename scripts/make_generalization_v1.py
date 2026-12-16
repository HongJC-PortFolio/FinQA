"""독립 일반화 평가용 신규 200문항 (generalization_v1) 생성 및 동결.

원본 FinQA dev split에서 프로젝트에 한 번도 쓰이지 않은 문항만 골라
단일 연산 100 + 복합 연산 100문항을 만들고, 50 → 100 → 150 → 200 누적 블록
(블록마다 단일 25 + 복합 25)으로 순서를 고정한다.

- 전처리는 prepare_data.py의 build_input / labels / label_consistent를 그대로 쓴다.
- 기존 사용 문항은 기존 manifest의 ID 목록, dev_unans 선정 절차의 재현,
  정보 부족 검토 보고서의 FinQA ID 문자열만으로 확인한다 (기존 정답 파일은 읽지 않는다).
- test split은 읽지 않는다.
- 이미 출력 파일이 있으면 멈춘다. --verify는 다시 만들어 저장된 파일과 바이트 단위로 비교한다.

  python scripts/make_generalization_v1.py --finqa_dir FinQA
  python scripts/make_generalization_v1.py --finqa_dir FinQA --verify
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'scripts', ROOT / 'scoring'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_dev_unans as mdu  # noqa: E402
import prepare_data as pd  # noqa: E402

NAME = 'generalization_v1'
VERSION = '1.0.0'
SPLIT = 'dev'
SOURCE_REPO = 'https://github.com/czyssrs/FinQA'
N_PER_TYPE = 100
N_BLOCKS = 4
PER_BLOCK = N_PER_TYPE // N_BLOCKS          # 블록마다 유형별 25
KINDS = ('single', 'multi')

OUT_DIR = Path('data_processed') / NAME
OUT_FILES = ('questions.jsonl', 'answers.jsonl', 'cumulative_blocks.json',
             'selection_audit.json', 'manifest.json')
MAIN_MANIFEST = Path('data_processed') / 'manifest.json'
UNANS_MANIFEST = Path('data_processed') / 'dev_unans_manifest.json'
REVIEW_REPORT = Path('reports') / 'unanswerable_review.md'
ID_RE = re.compile(r'[A-Z][A-Z0-9.\-]*/\d{4}/page_\d+\.pdf-\d+')
# 다시 만들 때 달라져도 되는 manifest 항목 (생성 시점의 저장소 커밋)
VOLATILE = ('git_commit',)


# ─────────────────────────────────────────────
# 식별자와 정규화
# ─────────────────────────────────────────────
def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def page_of(fid: str) -> str:
    """'ADI/2009/page_49.pdf-1' → 'ADI/2009/page_49.pdf' (페이지 단위)."""
    return fid.rsplit('-', 1)[0]


def doc_of(fid: str) -> str:
    """'ADI/2009/page_49.pdf-1' → 'ADI/2009' (회사·연도 보고서 단위)."""
    return '/'.join(fid.split('/')[:2])


def norm_question(q: str) -> str:
    return ' '.join(re.sub(r'[^\w%.$]+', ' ', q.lower()).split()).strip(' .')


def content_key(e) -> str:
    body = [e['pre_text'], e['post_text'], e['table']]
    return sha(json.dumps(body, ensure_ascii=False, sort_keys=True).encode('utf-8'))


def dumps(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


# ─────────────────────────────────────────────
# 기존 사용 문항 (허용된 메타데이터만)
# ─────────────────────────────────────────────
def used_reference(root: Path, dev):
    """기존 프로젝트에서 쓰인 FinQA ID를 묶음별로 돌려준다.

    eval_official      공식 평가 92문항의 원본 (manifest id_map)
    dev30              개발 30문항 (manifest id_map)
    dev_unans_walked   dev 정보 부족 문항을 만들 때 검토한 후보 전부 (선정 10, 검토 탈락 포함)
    eval_unans_review  평가 정보 부족 문항 원본 20개 (제외된 8문항 포함, 검토 보고서의 ID 문자열)
    """
    main = json.loads((root / MAIN_MANIFEST).read_text(encoding='utf-8'))
    unans = json.loads((root / UNANS_MANIFEST).read_text(encoding='utf-8'))
    dev30 = set(main['id_map']['dev'].values())

    # dev30을 dev 원본만으로 재현해 manifest와 같은지 확인한다
    bad = {e['id'] for e in dev if not pd.label_consistent(e)}
    rep = pd.sample_sorted([e for e in dev if len(e['qa']['steps']) == 1 and e['id'] not in bad],
                           pd.N_DEV // 2, 'dev-single') + \
        pd.sample_sorted([e for e in dev if len(e['qa']['steps']) >= 2 and e['id'] not in bad],
                         pd.N_DEV - pd.N_DEV // 2, 'dev-multi')
    if {e['id'] for e in rep} != dev30:
        raise SystemExit('dev30 재현 실패: dev 원본 또는 manifest가 기존과 다릅니다')

    walked = set()
    for kind, n in sorted(unans['selection']['walked'].items()):
        order = mdu.candidate_order(dev, dev30, f'dev-unans-{kind}', kind, Counter())
        walked |= {e['id'] for e in order[:n]}
    chosen = set(unans['id_map']['dev'].values())
    if not (chosen <= walked and set(mdu.REVIEW_REJECTED) <= walked):
        raise SystemExit('dev_unans 후보 재현 실패')

    review = set(ID_RE.findall((root / REVIEW_REPORT).read_text(encoding='utf-8')))
    groups = {
        'eval_official': set(main['id_map']['eval'].values()),
        'dev30': dev30,
        'dev_unans_walked': walked,
        'eval_unans_review': review,
    }
    files = {str(p).replace('\\', '/'): pd.sha256_file(root / p)
             for p in (MAIN_MANIFEST, UNANS_MANIFEST, REVIEW_REPORT)}
    return groups, files, main


# ─────────────────────────────────────────────
# 후보와 선정
# ─────────────────────────────────────────────
def candidates(dev, used: set):
    """중복·사용 문항을 빼고 유형별 후보를 돌려준다. 제외 사유는 처음 걸린 하나만 센다."""
    by_id = {e['id']: e for e in dev}
    used_dev = [by_id[i] for i in sorted(used) if i in by_id]
    used_q = {norm_question(e['qa']['question']) for e in used_dev}
    used_c = {content_key(e) for e in used_dev}
    used_pages = {page_of(i) for i in used}
    used_docs = {doc_of(i) for i in used}

    excluded, overlap = Counter(), Counter()
    pool = {k: [] for k in KINDS}
    seen = set()
    for e in sorted(dev, key=lambda e: e['id']):
        fid, q, c = e['id'], norm_question(e['qa']['question']), content_key(e)
        hits = {
            'finqa_id': fid in used,
            'question': q in used_q,
            'content': c in used_c,
            'page': page_of(fid) in used_pages,
            'document': doc_of(fid) in used_docs,
        }
        for k, v in hits.items():
            overlap[k] += v
        reason = next((k for k, v in hits.items() if v), None)
        if reason is None and not pd.label_consistent(e):
            reason = 'label_mismatch'
        if reason is None and (q, c) in seen:
            reason = 'within_set_duplicate'
        if reason:
            excluded[reason] += 1
            continue
        seen.add((q, c))
        pool[pd.labels(e)['type']].append(e)
    return pool, dict(excluded), dict(overlap)


def select(pool):
    """유형별로 시드 42로 섞은 순서를 따르되, 같은 문서·페이지가 덜 쓰인 후보를 먼저 고른다.

    단일, 복합을 번갈아 한 문항씩 고른다. 매번 (선택된 같은 문서 수, 같은 페이지 수, 섞인 순서)가
    가장 작은 후보를 고른다. 문항 내용(질문, 정답, 계산식)은 보지 않는다.
    """
    order = {}
    for kind in KINDS:
        items = sorted(pool[kind], key=lambda e: e['id'])
        if len(items) < N_PER_TYPE:
            raise SystemExit(f'[{kind}] 후보 {len(items)}개 < 필요 {N_PER_TYPE}개')
        pd.rng(f'{NAME}-{kind}').shuffle(items)
        order[kind] = items
    picked = {k: [] for k in KINDS}
    docs, pages, taken = Counter(), Counter(), set()
    for _ in range(N_PER_TYPE):
        for kind in KINDS:
            best = min(((docs[doc_of(e['id'])], pages[page_of(e['id'])], rank), e)
                       for rank, e in enumerate(order[kind]) if e['id'] not in taken)[1]
            picked[kind].append(best)
            taken.add(best['id'])
            docs[doc_of(best['id'])] += 1
            pages[page_of(best['id'])] += 1
    return picked


def build(dev, used: set):
    pool, excluded, overlap = candidates(dev, used)
    picked = select(pool)

    stats = {'punct_removed': 0, 'dash_replaced': 0, 'dash_exception_ids': set()}
    questions, answers, blocks = [], [], []
    n = 0
    for b in range(N_BLOCKS):
        items = [e for kind in KINDS for e in picked[kind][b * PER_BLOCK:(b + 1) * PER_BLOCK]]
        items.sort(key=lambda e: e['id'])
        pd.rng(f'{NAME}-block{b + 1}').shuffle(items)
        qids = []
        for e in items:
            n += 1
            qid = f'G{n:03d}'
            qids.append(qid)
            questions.append({'qid': qid, **pd.build_input(e, stats)})
            answers.append({'qid': qid, 'finqa_id': e['id'], **pd.labels(e), 'removed_evidence': []})
        blocks.append({'block': b + 1, 'qids': qids,
                       'composition': dict(Counter(pd.labels(e)['type'] for e in items))})

    cumulative = {}
    acc = []
    for blk in blocks:
        acc = acc + blk['qids']
        cumulative[str(len(acc))] = list(acc)
    blocks_obj = {'dataset': NAME, 'version': VERSION, 'blocks': blocks, 'cumulative': cumulative}

    chosen = [e for kind in KINDS for e in picked[kind]]
    sel_docs = Counter(doc_of(e['id']) for e in chosen)
    sel_pages = Counter(page_of(e['id']) for e in chosen)
    qid_of = {a['finqa_id']: a['qid'] for a in answers}
    audit = {
        'dataset': NAME,
        'candidates_examined': len(dev),
        'excluded_by_first_reason': excluded,
        'overlap_with_used (non-exclusive)': overlap,
        'pool': {k: {'questions': len(v), 'documents': len({doc_of(e['id']) for e in v}),
                     'pages': len({page_of(e['id']) for e in v})} for k, v in pool.items()},
        'pool_documents_total': len({doc_of(e['id']) for v in pool.values() for e in v}),
        'selected_diversity': {
            'documents': len(sel_docs), 'max_questions_per_document': max(sel_docs.values()),
            'pages': len(sel_pages), 'max_questions_per_page': max(sel_pages.values()),
        },
        'pick_order': {k: [qid_of[e['id']] for e in picked[k]] for k in KINDS},
    }
    key = lambda r: r['qid']  # noqa: E731
    files = {
        'questions.jsonl': pd.to_jsonl(sorted(questions, key=key)),
        'answers.jsonl': pd.to_jsonl(sorted(answers, key=key)),
        'cumulative_blocks.json': dumps(blocks_obj),
        'selection_audit.json': dumps(audit),
    }
    cleaning = {'punct_sentences_removed': stats['punct_removed'],
                'dash_cells_replaced': stats['dash_replaced'],
                'dash_exception_items': len(stats['dash_exception_ids'])}
    return files, dict(questions=questions, answers=answers, blocks=blocks_obj,
                       audit=audit, cleaning=cleaning)


# ─────────────────────────────────────────────
# 검증
# ─────────────────────────────────────────────
def validate(files, parsed, used: set):
    from agents.schemas import QuestionInput
    import score

    qs, ans, blocks = parsed['questions'], parsed['answers'], parsed['blocks']
    expected = [f'G{i:03d}' for i in range(1, 2 * N_PER_TYPE + 1)]
    assert [q['qid'] for q in sorted(qs, key=lambda r: r['qid'])] == expected, 'qid 이상'
    assert {a['qid'] for a in ans} == set(expected), 'qid 불일치'
    fids = [a['finqa_id'] for a in ans]
    assert len(set(fids)) == len(fids), '원본 ID 중복'
    assert not set(fids) & used, '기존 사용 문항 포함'
    assert not {page_of(f) for f in fids} & {page_of(u) for u in used}, '기존 사용 페이지 포함'
    assert not {doc_of(f) for f in fids} & {doc_of(u) for u in used}, '기존 사용 문서 포함'

    raw = files['questions.jsonl'].decode('utf-8')
    for line in raw.splitlines():
        row = json.loads(line)
        assert set(row) == pd.QUESTION_KEYS, '질문 파일 키 이상'
        QuestionInput.model_validate(row)
        assert row['question'].strip() and row['table'], f"{row['qid']}: 빈 질문 또는 표"
    leaked = [f for f in fids if f in raw or page_of(f) in raw]
    assert not leaked, '질문 파일에 원본 ID 누출'
    # 평가 항목은 키로만 들어올 수 있다: 최상위 키 집합과 QuestionInput(extra=forbid)이 막는다
    for line in raw.splitlines():
        row = json.loads(line)
        nested = {k for t in row['text'] for k in t} | {k for r in row['table'] for k in r}
        assert nested <= {'id', 'part', 'sent', 'cells'}, '질문 파일에 평가 항목 누출'

    qmap = {q['qid']: q for q in qs}
    for a in ans:
        missing = set(a['gold_inds']) - pd.input_ids(qmap[a['qid']])
        assert not missing, f"{a['qid']}: 근거 ID가 입력에 없음"
        result = score.judge(a, 'answered', a['exe_ans'] if a['answer_type'] == 'number'
                             else a['answer_text'])
        assert result.startswith('correct'), f"{a['qid']}: 정답을 채점기가 맞다고 보지 않음"
    assert Counter(a['type'] for a in ans) == Counter(single=N_PER_TYPE, multi=N_PER_TYPE)

    types = {a['qid']: a['type'] for a in ans}
    seen = []
    for b in blocks['blocks']:
        assert len(b['qids']) == 2 * PER_BLOCK and not set(b['qids']) & set(seen), '블록 이상'
        assert Counter(types[q] for q in b['qids']) == Counter(single=PER_BLOCK, multi=PER_BLOCK)
        seen += b['qids']
        assert blocks['cumulative'][str(len(seen))] == seen, '누적 블록 이상'
    assert sorted(seen) == expected
    sizes = sorted(int(k) for k in blocks['cumulative'])
    for small, large in zip(sizes, sizes[1:]):
        assert set(blocks['cumulative'][str(small)]) < set(blocks['cumulative'][str(large)])
    return True


# ─────────────────────────────────────────────
# manifest
# ─────────────────────────────────────────────
def manifest(files, parsed, *, source_sha, revision, groups, ref_files, git_commit):
    used = set().union(*groups.values())
    gen = {p: pd.sha256_file(ROOT / 'scripts' / p)
           for p in ('make_generalization_v1.py', 'prepare_data.py', 'make_dev_unans.py')}
    return {
        'dataset': NAME,
        'version': VERSION,
        'purpose': '독립 일반화 평가용 신규 문항. 기존 공식 평가 92문항을 대체하지 않는다.',
        'git_commit': git_commit,
        'source': {'repository': SOURCE_REPO, 'revision': revision, 'split': SPLIT,
                   'file': f'dataset/{SPLIT}.json', 'sha256': source_sha,
                   'license': 'MIT (FinQA, Copyright (c) 2021 Zhiyu Chen)',
                   'test_split_used': False},
        'seed': pd.SEED,
        'rng_tags': [f'{NAME}-{k}' for k in KINDS] + [f'{NAME}-block{b + 1}' for b in range(N_BLOCKS)],
        'algorithm': [
            'dev.json 전체를 FinQA ID 순으로 정렬한다.',
            '기존 사용 문항과 겹치는 문항을 뺀다: FinQA ID → 정규화 질문 → 본문·표 → 페이지 → 문서(회사/연도) 순.',
            'prepare_data.label_consistent를 통과하지 못한 문항을 뺀다.',
            '같은 정규화 질문과 같은 본문·표를 가진 후보는 처음 것만 남긴다.',
            '유형(steps==1 단일, 2 이상 복합)별로 ID 순 정렬 후 random.Random("42-<rng tag>")로 섞는다.',
            '단일·복합을 번갈아 100번씩 고르되, 이미 고른 같은 문서 수·같은 페이지 수가 적은 후보를 먼저, 같으면 섞인 순서를 따른다.',
            '유형별 선택 순서 1-25, 26-50, 51-75, 76-100을 블록 1-4에 넣는다.',
            '블록 안의 50문항을 ID 순 정렬 후 "42-generalization_v1-block<k>"로 섞어 G001부터 차례로 qid를 붙인다.',
            '입력은 prepare_data.build_input, 정답은 prepare_data.labels를 그대로 쓴다.',
        ],
        'used_reference': {
            'files_sha256': ref_files,
            'groups': {k: len(v) for k, v in sorted(groups.items())},
            'union': len(used),
            'note': '기존 정답 파일과 평가 질문 파일은 읽지 않았다. eval_unans_review는 검토 보고서에서 FinQA ID 문자열만 정규식으로 뽑았다.',
        },
        'exclusions': parsed['audit']['excluded_by_first_reason'],
        'overlap_checks': {
            'counts (non-exclusive)': parsed['audit']['overlap_with_used (non-exclusive)'],
            'unverified': [
                '기존 사용 문항 중 test split 원본(공식 평가 및 정보 부족 원본)과의 질문 문자열·본문/표 비교는 '
                'test 원본을 쓰지 않으므로 하지 않았다. 해당 문항과는 ID·페이지·문서 식별자로만 비교했다.',
                '기존 manifest와 문서에 ID로 남지 않은 비공식 사용(대화형 확인 등)은 확인할 수 없다.',
            ],
        },
        'selected': {'total': len(parsed['answers']),
                     'by_type': dict(Counter(a['type'] for a in parsed['answers']))},
        'blocks': {str(b['block']): b['qids'] for b in parsed['blocks']['blocks']},
        'cumulative_sizes': sorted(int(k) for k in parsed['blocks']['cumulative']),
        'id_map': {a['qid']: a['finqa_id'] for a in parsed['answers']},
        'preprocessing': {'reused': 'scripts/prepare_data.py (build_input, labels, label_consistent)',
                          **parsed['cleaning']},
        'generator_sha256': gen,
        'output_sha256': {k: sha(v) for k, v in files.items()},
        'reproduce': f'python scripts/make_generalization_v1.py --finqa_dir <FinQA clone at {revision}> --verify',
    }


def strip_volatile(m: dict) -> dict:
    return {k: v for k, v in m.items() if k not in VOLATILE}


# ─────────────────────────────────────────────
# main
# ─────────────────────────────────────────────
def make(finqa_dir, root: Path = ROOT):
    dev, path = pd.load_split(finqa_dir, SPLIT)
    pd.verify_split(dev, SPLIT)
    groups, ref_files, main = used_reference(root, dev)
    source_sha = pd.sha256_file(path)
    if source_sha != main['source_sha256'][f'{SPLIT}.json']:
        raise SystemExit('dev.json SHA256이 기존 manifest와 다릅니다')
    used = set().union(*groups.values())
    files, parsed = build(dev, used)
    validate(files, parsed, used)
    files2, _ = build(dev, used)
    assert all(files[k] == files2[k] for k in files), '같은 시드 재생성 결과가 다릅니다'
    m = manifest(files, parsed, source_sha=source_sha, revision=main['finqa_commit'],
                 groups=groups, ref_files=ref_files, git_commit=pd.git_commit(str(root)))
    return files, m


def write_new(out_dir: Path, files: dict):
    existing = [n for n in OUT_FILES if (out_dir / n).exists()]
    if existing:
        raise SystemExit(f'이미 동결된 파일이 있어 쓰지 않습니다: {existing}')
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in OUT_FILES:
        with open(out_dir / name, 'xb') as f:
            f.write(files[name])


def verify_saved(out_dir: Path, files: dict, m: dict):
    for name in OUT_FILES[:-1]:
        assert (out_dir / name).read_bytes() == files[name], f'{name}: 다시 만든 결과와 다릅니다'
    saved = json.loads((out_dir / 'manifest.json').read_text(encoding='utf-8'))
    assert strip_volatile(saved) == strip_volatile(m), 'manifest: 다시 만든 결과와 다릅니다'
    for name, h in saved['output_sha256'].items():
        assert sha((out_dir / name).read_bytes()) == h, f'{name}: SHA256 불일치'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--finqa_dir', default='FinQA')
    ap.add_argument('--out_dir', default=str(OUT_DIR))
    ap.add_argument('--verify', action='store_true', help='다시 만들어 저장된 파일과 비교만 한다')
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not args.verify:   # 계산 전에 먼저 막는다
        existing = [n for n in OUT_FILES if (out_dir / n).exists()]
        if existing:
            raise SystemExit(f'이미 동결된 파일이 있어 쓰지 않습니다: {existing}')
    files, m = make(args.finqa_dir)
    files = {**files, 'manifest.json': dumps(m)}
    if args.verify:
        verify_saved(out_dir, files, m)
        print('검증 통과: 저장된 파일이 같은 시드로 다시 만든 결과와 같습니다')
        return
    write_new(out_dir, files)
    a = json.loads(files['selection_audit.json'])
    print(f"저장: {out_dir} | 선택 {m['selected']} | 제외 {m['exclusions']}")
    print(f"후보 {a['pool']} | 선택 다양성 {a['selected_diversity']}")


if __name__ == '__main__':
    main()
