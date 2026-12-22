"""Download public source URLs in the pinned XL release. Never execute downloaded files."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

import requests
from agent.logging import sha, atomic, read, stamp
from .xl_release import X, O, REV
END = float("inf")

REPORTS = X/'reports'
STATUS = REPORTS/'documents'
FILES = X/'documents'
DATA = X/'original/data'
GIB=2**30

def rows(table):
    with (DATA/(table+'.jsonl')).open() as f:
        yield from map(json.loads, f)

def normalize(*,dry_run=False):
    release=read(REPORTS/'revision.json')
    assert release['revision']==REV
    for name,h in release['sha256'].items():
        assert sha(X/'original'/name)==h
    docs={d["document_id"]:d for d in rows('documents')}
    assert len(docs)==len({d["url"] for d in docs.values()})==292
    sources=defaultdict(set)
    stats=Counter()
    questions=[]
    for table in ('qa_single_doc','qa_cross_doc'):
        for q in rows(table):
            stats[table]+=1
            stats['none_answers']+=q['answer']['format']=='None'
            stats['metadata_unanswerable']+=q['metadata']['is_unanswerable']
            refs=[]
            for d in ([q['document']] if 'document' in q else q['documents']):
                did=d['document_id']
                assert d['url']==docs[did]['url']
                pages=d["evidence_pages"]
                assert d.get("evidence_page_numbering")=="pdf_index" and all(type(p) is int for p in pages)
                bad=[p for p in pages if not 1<=p<=docs[did]["page_count"]]
                stats['out_of_range']+=len(bad)
                refs.append(dict(document_id=did,pdf_pages_1based=pages,invalid_1based=bad,
                                 keys_0based=[[did,p-1] for p in pages if p not in bad]))
                sources[did].add(table)
            questions.append(dict(**q,release_revision=REV,split="external_test",pdf_evidence=refs))
    assert len(questions)==len({q['question_id'] for q in questions})==1345
    path=X/'processed/questions.jsonl'
    if not dry_run and not path.exists():
        tmp=path.with_suffix('.tmp')
        with tmp.open('w') as f:
            for q in questions:
                print(json.dumps(q,ensure_ascii=False),file=f)
        tmp.rename(path)
    stats.update(documents=len(docs),pages=sum(d['page_count'] for d in docs.values()),
                 bytes=sum(d['file_size_bytes'] for d in docs.values()),single_docs=sum('qa_single_doc' in s for s in sources.values()))
    if not dry_run:
        atomic(REPORTS/'release_stats.json',dict(**stats,sha256=sha(path),revision=REV))
    print(stats)
    return sorted(docs.values(),key=lambda d:('qa_single_doc' not in sources[d['document_id']],d['page_count']))

def check(path,d):
    with path.open('rb') as f:
        if b'%PDF-' not in f.read(1024):
            return dict(status='not_pdf')
    p=subprocess.run(['pdfinfo',str(path)],text=True,errors='replace',capture_output=True,timeout=90,
                     env=dict(os.environ,LC_ALL="C"))
    m=re.search(r'^Pages:\s+(\d+)',p.stdout,re.M)
    if p.returncode or not m:
        return dict(status="pdf_error",reason=p.stderr[-350:])
    pages=int(m[1])
    size=path.stat().st_size
    status='ok' if pages==d['page_count'] and size==d['file_size_bytes'] else 'version_drift'
    return dict(status=status,actual_pages=pages,bytes=size,sha256=sha(path),
                page_match=pages==d['page_count'],byte_match=size==d['file_size_bytes'])

def stopped():
    return (time.time()>=END-120 or (REPORTS/'STOP').exists() or shutil.disk_usage(X).free<35*GIB)

def download(d):
    did=d['document_id']
    assert re.fullmatch(r"doc_\d+",did)
    path=FILES/(did+'.pdf')
    tmp=path.with_suffix('.part')
    record=STATUS/(did+'.json')
    meta={k:d[k] for k in ('url','document_id','file_size_bytes','page_count')}
    url=d['url']
    assert urlparse(url).scheme=='https' and urlparse(url).hostname==d['source_host']
    if path.exists():
        return dict(**meta,**check(path,d))
    if urlparse(url).hostname in {'dl.booksee.org','dl.libcats.org'}:
        return dict(**meta,status='terms_review',reason='unverified third-party book distribution')
    for attempt in range(3):
        if stopped():
            return dict(**meta,status='deferred')
        offset=tmp.stat().st_size if tmp.exists() else 0
        if offset==d['file_size_bytes']:
            valid=check(tmp,d)
            if valid['status']=='ok':
                tmp.rename(path)
                return dict(**meta,**valid)
        headers={'Accept-Encoding':'identity','User-Agent':'LongDocResearch/1.0 (XL-DocBench academic evaluation)'}
        if offset:
            headers['Range']=f'bytes={offset}-'
        meta.update(attempt=attempt+1,time=stamp(),offset=offset)
        try:
            with requests.get(url,stream=True,headers=headers,timeout=(10,45),
                              verify='/etc/ssl/certs/ca-certificates.crt') as r:
                meta.update(http=r.status_code,final_host=urlparse(r.url).hostname)
                if not r.url.startswith('https://'):
                    return dict(**meta,status='redirect_review')
                if r.status_code in (401,403,407,451):
                    return dict(**meta,status='access_denied')
                if r.status_code in (404,410):
                    return dict(**meta,status='unavailable')
                if r.status_code==429:
                    return dict(**meta,status='rate_limited',retry_after=r.headers.get('Retry-After'))
                if r.status_code==416:
                    return dict(**meta,status='range_error')
                r.raise_for_status()
                if r.status_code==206 and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    return dict(**meta,status='range_error')
                start=time.monotonic()
                with tmp.open('ab' if r.status_code==206 else 'wb') as f:
                    for chunk in r.iter_content(256*1024):
                        if stopped():
                            return dict(**meta,status='deferred')
                        if f.tell()+len(chunk)>max(d['file_size_bytes']*2,64*2**20):
                            return dict(**meta,status='oversize')
                        f.write(chunk)
                        if time.monotonic()-start>300:
                            raise TimeoutError('elapsed>300s')
                valid=check(tmp,d)
                if valid['status'] in ('ok','version_drift'):
                    tmp.rename(path)
                return dict(**meta,**valid)
        except (requests.RequestException,TimeoutError,subprocess.TimeoutExpired) as err:
            meta['last_error']=str(err)[:400]
            if attempt<2:
                time.sleep(3*2**attempt)
    return dict(**meta,status='download_error')

def one(d):
    try:
        data=download(d)
    except Exception as e:
        data=dict(**d,status="error",reason=repr(e)[:300])
    data["updated"]=stamp()
    atomic(STATUS/(d['document_id']+'.json'),data)
    print(stamp(),d['document_id'],data['status'],data.get('http'),data.get('bytes'),data.get('last_error','')[:150])
    time.sleep(1.5)
    return data

def summary():
    result={p.stem:read(p) for p in sorted(STATUS.glob('*.json'))}
    ok={did for did,d in result.items() if d['status']=='ok'}
    hashes=defaultdict(list)
    for k,v in result.items():
        if v.get("sha256"):
            hashes[v['sha256']].append(k)
    qa=Counter()
    for table in ('qa_single_doc','qa_cross_doc'):
        for q in rows(table):
            if all(d['document_id'] in ok for d in ([q['document']] if 'document' in q else q['documents'])):
                qa[table]+=1
    report=dict(time=stamp(),revision=REV,attempted=len(result),statuses=Counter(d['status'] for d in result.values()),
                verified_pages=sum(result[k]['actual_pages'] for k in ok),complete_contexts=qa,
                duplicates={k:v for k,v in hashes.items() if len(v)>1})
    atomic(REPORTS/'download_summary.json',report)
    atomic(REPORTS/'download_manifest.json',result)
    print(report)

def run(args):
    STATUS.mkdir(exist_ok=True)
    with (REPORTS/'download.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        docs=normalize(dry_run=args.dry_run)
        stop=REPORTS/'STOP'
        if not args.dry_run:
            if args.resume and stop.exists():
                stop.rename(REPORTS/('STOP.'+str(time.time_ns())))
            if stop.exists():
                raise SystemExit("Paused. Use --resume to restart.")
            atomic(REPORTS/'download_pid.json',dict(pid=os.getpid(),time=stamp(),argv=sys.argv))
        pending=[]
        for d in docs:
            path=STATUS/(d['document_id']+'.json')
            if not path.exists() or read(path)['status'] in ('download_error','deferred','error'):
                pending.append(d)
        if args.limit:
            pending=pending[:args.limit]
        print("Pending",len(pending),"stop flag",stop.exists(),"destination",FILES)
        if args.dry_run:
            return
        with ThreadPoolExecutor(max_workers=2) as pool:
            for start in range(0,len(pending),8):
                if stopped():
                    break
                batch=pending[start:start+8]
                for future in as_completed([pool.submit(one,d) for d in batch]):
                    future.result()
                summary()
        summary()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('--detach',action='store_true')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--resume',action='store_true',help='Archive the local STOP marker under the download lock')
    parser.add_argument('--dry-run',action='store_true',help='Count outstanding files offline without changing STOP')
    args=parser.parse_args()
    if args.dry_run and args.detach:
        parser.error('Run --dry-run in foreground')
    if args.detach:
        with (O/'xl_documents.log').open("a") as log:
            p=subprocess.Popen([sys.executable,'-B','-u','-m',__spec__.name,'--limit',str(args.limit)]+(['--resume'] if args.resume else []),
                               start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            print('download pid',p.pid)
    else:
        run(args)
