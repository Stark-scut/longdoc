"""Read-only evidence checks for mismatched editions and a ranked XL-DocBench gap report."""
import argparse
import csv
from collections import Counter, defaultdict
import fcntl
import os
import subprocess
import time
import unicodedata

from agent.logging import atomic, read, sha, stamp
from .xl_documents import FILES, STATUS, REPORTS, rows
from .xl_recover import ROOT


def normalize_text(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def explain(record, candidate):
    if candidate:
        if candidate.get('actual_pages') != candidate['expected_pages']:
            return 'version_review', '本地有 PDF，页数与清单不符'
        return 'version_review', '本地有 PDF，页数相同但文件字节数不同'
    if record['status'] == 'terms_review':
        return 'not_attempted', '来源授权待核查，未请求'
    if record['status'] == 'not_pdf':
        return 'response_error', '响应未包含有效 PDF 文件头'
    if record.get('error'):
        reason = {'SSLError':'TLS 连接异常', 'ProxyError':'代理连接异常',
                  'ReadTimeout':'读取超时', 'ChunkedEncodingError':'传输中断或数据不完整'}
        return 'network_error', reason.get(record['error'], record['error'])
    if record['status'] in ('range_mismatch','overlap_mismatch'):
        return 'resume_error', '断点续传校验未通过'
    if record.get('http',0) and record['http'] >= 400:
        code = record['http']
        reason = {403:'拒绝访问',404:'未找到该地址',429:'请求频率受限',503:'服务不可用'}
        return 'http_error', f"HTTP {code} {reason.get(code,'请求未成功')}"
    return 'other', record['status']


def diagnostics(docs, missing, status, report, latest):
    local = {r['document_id']:r for r in report if os.path.isfile(r['path'])}
    probes = {p.stem:read(p) for p in sorted(ROOT.glob('probes/*/doc_*.json'))}
    data = []
    for did in missing:
        doc, pdf, probe = docs[did], local.get(did, {}), probes.get(did, {})
        trial = latest.get(did, status[did])
        category, reason = explain(trial, pdf)
        data.append([did, category, reason, doc['url'], trial.get('url'), trial.get('http'),
                     trial.get('error'), trial.get('time'), doc['page_count'], pdf.get('actual_pages'),
                     doc['file_size_bytes'], pdf.get('bytes'), pdf.get('path'), probe.get('time'),
                     probe.get('http'), probe.get('error'), probe.get('pdf_header')])
    for name, subset in [('gap_details', data),
                         ('download_failures', [r for r in data if r[1] not in ('not_attempted','version_review')])]:
        tmp = ROOT/f'{name}.{os.getpid()}.tmp'
        with tmp.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['document_id','category','reason','original_url','last_download_url','http',
                             'error','download_time','expected_pages','actual_pages','expected_bytes',
                             'actual_bytes','local_pdf','probe_time','probe_http','probe_error','probe_pdf_header'])
            writer.writerows(subset)
        tmp.replace(ROOT/(name+'.csv'))
    return Counter(r[1] for r in data)


def inspect_pdf(pdf, meta, refs):
    """Screen only. A matching quote cannot establish whole-document identity."""
    result = dict(path=str(pdf), sha256=sha(pdf), expected_pages=meta['page_count'],
                  bytes=pdf.stat().st_size, expected_bytes=meta['file_size_bytes'])
    try:
        proc = subprocess.run(['pdftotext', '-enc', 'UTF-8', str(pdf), '-'],
                              timeout=120, capture_output=True, check=True)
    except (subprocess.SubprocessError, OSError) as exc:
        return dict(result, error=str(exc)[:300])
    pages = proc.stdout.decode('utf-8', errors='replace').split('\f')
    if not pages[-1].strip():
        pages.pop()
    pages = [normalize_text(p) for p in pages]
    comparisons = []
    skipped = 0
    for qid, ref in refs:
        evidence = ref['evidence_pages']
        for idx, item in enumerate(ref.get('evidence_items', [])):
            excerpt = normalize_text(item.get('quote') or '')
            if item.get('evidence_kind') != 'supporting_excerpt' or len(excerpt) < 40 or not evidence:
                skipped += 1
                continue
            hits = [i for i, p in enumerate(pages, 1) if excerpt in p]
            comparisons.append(dict(question=qid, item=idx, evidence=evidence, hits=hits,
                                    same_page=bool(set(evidence).intersection(hits))))
    outside = sorted({p for _, ref in refs for p in ref['evidence_pages'] if not 1 <= p <= len(pages)})
    return dict(result, actual_pages=len(pages), outside=outside, tested=len(comparisons),
                same_page=sum(c['same_page'] for c in comparisons), skipped=skipped,
                other_page=sum(bool(c['hits']) and not c['same_page'] for c in comparisons),
                comparisons=comparisons)


def audit():
    docs = {d['document_id']:d for d in rows('documents')}
    started = stamp()
    status = {i:read(STATUS/(i+'.json')) for i in docs}
    matched = {i for i in docs if status[i]['status']=='ok' and (FILES/(i+'.pdf')).is_file()}
    missing = set(docs)-matched
    refs = defaultdict(list)
    gains = Counter()
    coverage = Counter()
    for table in ('qa_single_doc','qa_cross_doc'):
        for q in rows(table):
            sources = [q['document']] if 'document' in q else q['documents']
            need = {d['document_id'] for d in sources} - matched
            if not need:
                coverage[table] += 1
            if len(need) == 1:
                gains.update(need)
            for d in sources:
                refs[d['document_id']].append((q['question_id'],d))
    candidates = [FILES/(i+'.pdf') for i in sorted(missing) if status[i]['status']=='version_drift']
    candidates.extend(sorted(ROOT.glob('20*/*.review.pdf')))
    out = ROOT/'audit'
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for pdf in candidates:
        did = pdf.name.split('-')[0].split('.')[0]
        if did not in missing:
            continue
        cache = out/(pdf.stem+'-'+sha(pdf)[:12]+'.json')
        if not cache.exists():
            atomic(cache, inspect_pdf(pdf, docs[did], refs[did]))
        r = read(cache)
        if 'error' in r:
            print(did, r['error'])
        else:
            print(did, r['actual_pages'], '/', r['expected_pages'], 'pages,',
                  r['same_page'], '/', r['tested'], 'excerpts on expected pages,',
                  r['other_page'], 'elsewhere,', len(r['outside']), 'pages out of range')
        report.append(dict(document_id=did, detail=str(cache), **{k:v for k,v in r.items() if k!='comparisons'}))
    latest = {}
    for path in sorted(ROOT.glob('20*/doc_*.json')):
        trial = read(path)['trials'][-1]
        latest[path.stem] = trial
    ranked = sorted(missing, key=lambda i:(-gains[i],-len(refs[i]),i))
    categories = diagnostics(docs, ranked, status, report, latest)
    temporary = ROOT/f'gaps.csv.{os.getpid()}.tmp'
    with temporary.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['document_id','new_complete_contexts','total_questions','status','last_trial','http','error',
                         'expected_pages','expected_bytes','url'])
        for did in ranked:
            d = docs[did]
            trial = latest.get(did, {})
            writer.writerow([did,gains[did],len(refs[did]),status[did]['status'],
                             trial.get('status'),trial.get('http'),trial.get('error'),
                             d['page_count'],d['file_size_bytes'],d['url']])
    temporary.replace(ROOT/'gaps.csv')
    snapshot = dict(time=started,matched=len(matched), coverage=coverage, missing_or_mismatch=len(missing), categories=categories,
                    statuses=Counter(status[i]['status'] for i in missing))
    print(snapshot)
    atomic(ROOT/'audit.json',dict(**snapshot, candidates=report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true', help='Refresh during a download, then exit.')
    args = parser.parse_args()
    if not args.follow:
        return audit()
    with (REPORTS/'download.lock').open('r') as lock:
        previous = None
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                latest = max((p.stat().st_mtime_ns for p in ROOT.glob('20*/progress.json')),default=0)
                if latest != previous:
                    audit()
                    previous = latest
                time.sleep(60)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)
                return audit()


if __name__ == '__main__':
    main()
