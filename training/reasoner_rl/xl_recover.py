"""Repair public XL-DocBench downloads, preserving previous attempts and all ambiguous PDFs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

import requests
from agent.logging import atomic, read, sha, stamp
from .xl_documents import REPORTS, FILES, STATUS, check, normalize, summary, stopped

ROOT = REPORTS/'recovery'
BIS = 'https://www.bis.org/publications/'
# Public editions linked by the issuing institutions. Page and byte checks still apply.
# https://www.gov.uk/government/collections/financial-conduct-authority-annual-reports
GOV='https://assets.publishing.service.gov.uk/media/'
OFFICIAL={
    10:GOV+'5a823fc8e5274a2e8ab5848b/FCA_Annual_Report_16_17_WEB.PDF',
    21:GOV+'62d7be06d3bf7f28601a17c4/FCA_Annual_Report___Accounts_2021_22.pdf',
    74:GOV+'686faed410d550c668de3dd6/Financial_Conduct_Authority__FCA__Annual_Report_and_Accounts_202425__for_the_year_ended_31_March_2025_.pdf',
    106:GOV+'5b50b6b0e5274a732fa1559d/FCA_Annual_Report_17_18__WEB_.pdf',
    287:GOV+'66dec523044bcee9c14011b0/FCA_Annual_Report_2024__FINAL.pdf',
    57:'https://cdn.who.int/media/docs/default-source/essential-medicines/national-essential-medicines-lists-%28neml%29/afro_neml/nigeria-2020.pdf',
}
HOST_LOCKS = {}
LOCK = threading.Lock()
LAST = {}


def bis_link(number):
    # Only the primary, same-site PDF on these reviewed publication pages.
    article = 332 if number == 94 else number
    p = FILES / f'doc_{article:06d}.part'
    if not p.exists():
        return None
    links = re.findall(r'href="(https://www\.bis\.org/publications/[-a-zA-Z0-9_]+\.pdf)"',
                       p.read_text(errors='replace'))
    if number == 94:
        return BIS+'d424_es.pdf' if BIS+'d424_es.pdf' in links else None
    return links[0] if links else None


def candidates(doc, old):
    n = int(doc['document_id'][4:])
    u = doc['url']
    if old['status'] in ('ok','terms_review','version_drift'):
        return []
    if n in OFFICIAL:
        return [OFFICIAL[n]]
    if doc['source_host']=='www.bis.org' and n in (14,31,94,99,101,124,126,136,212,332,356):
        link=bis_link(n)
        return [link] if link else []
    if old['status'] not in ('download_error','deferred','error'):
        return []
    if doc['source_host'] in ('occ.treas.gov','www.occ.treas.gov'):
        return [u.replace(doc['source_host'],'www.occ.gov',1),u]
    return [u]


def validate_range(value,offset,expected):
    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',value)
    if not m:
        return False
    start,end,total=map(int,m.groups())
    return start==offset and start<=end<total and total==expected


def download(doc,url,folder,mode):
    did=doc['document_id']
    target=ROOT/'parts'/(did+'-'+hashlib.sha256(url.encode()).hexdigest()[:12]+'.part')
    original=FILES/(did+'.part')
    # A server can return a different total length or different content at the
    # saved offset. In that case keep the old partial and fetch a separate copy.
    latest = max(ROOT.glob('20*/'+did+'.json'), default=None)
    prior = read(latest)['trials'][-1] if latest else {}
    restart = prior.get('url')==url and prior.get('status') in ('range_mismatch','overlap_mismatch')
    if restart:
        target = target.with_suffix('.restart.part')
    if not restart and not target.exists() and url==doc['url'] and original.is_file() and original.stat().st_size:
        with original.open('rb') as f:
            if b'%PDF-' in f.read(1024):
                shutil.copyfile(original,target)
    expected=doc['file_size_bytes']
    offset=target.stat().st_size if target.exists() else 0
    if offset==expected:
        previous=check(target,doc)
        if previous['status']=='ok':
            return dict(previous,resumed=offset),target
    if target.exists() and not offset:
        target.rename(folder/(target.name+'.empty'))
    # Recheck overlapping bytes before appending. A 200 in response to a Range
    # request is a full file, never an append. Keep prior partials for diagnosis.
    start=max(0,offset-65536)
    headers={'Accept-Encoding':'identity','User-Agent':'LongDocResearch/1.0 (XL-DocBench academic evaluation)'}
    if start:
        headers['Range']=f'bytes={start}-'
    with requests.Session() as session:
        session.max_redirects=6
        session.trust_env = mode=='environment'
        with session.get(url,headers=headers,stream=True,timeout=(12,50),
                         verify='/etc/ssl/certs/ca-certificates.crt') as r:
            meta=dict(http=r.status_code,final_host=urlparse(r.url).hostname,resumed=offset,
                      content_type=r.headers.get('Content-Type','')[:120])
            if any(not resp.url.startswith('https://') for resp in [*r.history,r]):
                return dict(meta,status='redirect_review'),None
            if r.status_code not in (200,206):
                return dict(meta,status='http_error'),None
            if r.status_code==206 and not validate_range(r.headers.get('Content-Range',''),start,expected):
                return dict(meta,status='range_mismatch',content_range=r.headers.get('Content-Range','')),None
            if r.status_code==200:
                start=0
            chunks=r.iter_content(128*1024)
            first=next(chunks,b'')
            if not start:
                if b'%PDF-' not in first[:1024]:
                    return dict(meta,status='not_pdf'),None
                if offset:
                    target.rename(folder/(target.name+'.previous'))
            else:
                with target.open('rb') as f:
                    f.seek(start)
                    overlap=f.read()
                if not first.startswith(overlap):
                    return dict(meta,status='overlap_mismatch'),None
                first=first[len(overlap):]
            begin=time.monotonic()
            with target.open('ab' if start else 'xb') as f:
                f.write(first)
                for block in chunks:
                    if stopped():
                        return dict(meta,status='paused'),None
                    if f.tell()+len(block)>max(expected*2,64*2**20):
                        return dict(meta,status='oversize'),None
                    f.write(block)
                    if time.monotonic()-begin>1800:
                        return dict(meta,status='time_budget'),None
            if r.status_code==206 and target.stat().st_size!=expected:
                return dict(meta,status='incomplete'),None
    return dict(meta,**check(target,doc)),target


def recover(doc,links,folder):
    did=doc['document_id']
    record=STATUS/(did+'.json')
    pdf=FILES/(did+'.pdf')
    old=read(record)
    trials=[]
    for u in links:
        if stopped() or pdf.exists():
            break
        host=urlparse(u).hostname
        with LOCK:
            lock=HOST_LOCKS.setdefault(host,threading.Lock())
        with lock:
            if stopped():
                break
            time.sleep(max(0,LAST.get(host,0)+1.5-time.monotonic()))
            mode = 'direct' if host in {'www.bis.org','cdn.who.int','assets.publishing.service.gov.uk','digitallibrary.un.org'} else 'environment'
            print(stamp(),did,host,'starting',mode,flush=True)
            try:
                trial,target=download(doc,u,folder,mode)
            except (requests.RequestException,TimeoutError,OSError) as exc:
                trial,target=dict(status='transport_error',error=type(exc).__name__,detail=str(exc)[:350]),None
            LAST[host]=time.monotonic()
        trial.update(url=u,time=stamp(),mode=mode)
        if target:
            trial['path']=str(target)
        if trial['status']=='ok':
            valid=check(target,doc)
            if valid['status']!='ok':
                raise ValueError(f'Failed second check for {did}')
            # Never replace an existing PDF. Both paths are on the same filesystem.
            atomic(folder/(did+'.json'),dict(id=did,previous=old,trials=trials+[trial]))
            os.link(target,pdf)
            target.rename(folder/(target.stem+'.verified.pdf'))
            trial['path']=str(pdf)
            atomic(record,dict(**{k:doc[k] for k in ('document_id','url','page_count','file_size_bytes')},
                               **valid,updated=stamp(),recovered_from=u,previous_status=old['status'],
                               http=trial.get('http'),final_host=trial.get('final_host',host),run=folder.name))
        elif trial['status']=='version_drift' and target:
            # Retain a separate copy for text verification. Never treat a full PDF as partial.
            review=folder/(target.stem+'.review.pdf')
            target.rename(review)
            trial['path']=str(review)
        trials.append(trial)
        atomic(folder/(did+'.json'),dict(id=did,previous=old,trials=trials))
        print(stamp(),did,host,trial['status'],trial.get('http'),trial.get('error',''),flush=True)
        if trial['status']=='ok' or trial.get('http') in (401,403,407,429,451):
            break
    return trials[-1]['status'] if trials else 'skipped'


def probe(doc, folder):
    """Check the original public URL with a normal GET without resuming or importing."""
    did = doc['document_id']
    url = doc['url']
    if read(STATUS/(did+'.json'))['status']=='terms_review' or stopped():
        print(did, 'skipped')
        return
    assert urlparse(url).scheme=='https' and urlparse(url).hostname==doc['source_host']
    result = dict(time=stamp(), url=url, expected_bytes=doc['file_size_bytes'],
                  proxy_configured=bool(requests.utils.get_environ_proxies(url).get('https')))
    try:
        with requests.get(url, headers={'Accept-Encoding':'identity',
                'User-Agent':'LongDocResearch/1.0 (XL-DocBench academic evaluation)'},
                stream=True, timeout=(12,20), verify='/etc/ssl/certs/ca-certificates.crt') as response:
            result.update(http=response.status_code, final_host=urlparse(response.url).hostname,
                          content_type=response.headers.get('Content-Type'),
                          content_length=response.headers.get('Content-Length'))
            if response.status_code==200:
                result['pdf_header'] = b'%PDF-' in next(response.iter_content(1024), b'')
    except requests.RequestException as e:
        result.update(error=type(e).__name__, detail=str(e)[-220:])
    atomic(folder/(did+'.json'), result)
    print(did, result, flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true',help='Network access and verified recovery. Default: dry run.')
    parser.add_argument('--ids',type=str,help='Comma-separated numeric document IDs')
    parser.add_argument('--detach',action='store_true')
    parser.add_argument('--probe',action='store_true',help='Check only response headers and the first KiB for --ids')
    args=parser.parse_args()
    if args.probe and (not args.apply or not args.ids or args.detach):
        parser.error('--probe requires --apply --ids and foreground execution')
    if args.detach:
        if not args.apply:
            parser.error('--detach requires --apply')
        ROOT.mkdir(parents=True,exist_ok=True)
        log=ROOT/('batch_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log')
        with log.open('x') as f:
            proc=subprocess.Popen([sys.executable,'-B','-u','-m',__spec__.name,'--apply']+
                (['--ids',args.ids] if args.ids else []),stdout=f,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,start_new_session=True)
        print('pid',proc.pid,'log',log)
        return
    chosen=set(map(int,args.ids.split(','))) if args.ids else None
    with (REPORTS/'download.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.probe:
            docs = {int(d['document_id'][4:]):d for d in normalize(dry_run=True)}
            folder = ROOT/'probes'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            print(folder)
            for n in dict.fromkeys(map(int,args.ids.split(','))):
                probe(docs[n],folder)
                time.sleep(1.5)
            return
        todo=[]
        for d in normalize(dry_run=True):
            did=d['document_id']
            if chosen is not None and int(did[4:]) not in chosen:
                continue
            links=candidates(d,read(STATUS/(did+'.json')))
            if links and not (FILES/(did+'.pdf')).exists():
                todo.append((d,links))
        # Verify a relocated link and a previously unreachable host before slow documents.
        priorities=[126,61,101,100,2,136,171,94,77,31,57,99,235,124,213,332,246,356,263,14,257,212,29,56]
        todo.sort(key=lambda pair: priorities.index(int(pair[0]['document_id'][4:]))
                  if int(pair[0]['document_id'][4:]) in priorities else 99)
        # Spread each site's consecutive jobs across the queue.
        ordered=[]
        while todo:
            prev=urlparse(ordered[-1][1][0]).hostname if ordered else None
            i=next((j for j,(_,links) in enumerate(todo) if urlparse(links[0]).hostname!=prev),0)
            ordered.append(todo.pop(i))
        todo=ordered
        print('candidates',len(todo),'proxy configured',bool(requests.utils.get_environ_proxies('https://www.bis.org').get('https')))
        if not args.apply or not todo:
            return
        if stopped():
            raise SystemExit('STOP or disk reserve')
        folder=ROOT/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        folder.mkdir(parents=True)
        (ROOT/'parts').mkdir(exist_ok=True)
        for name in ['download_summary.json','download_manifest.json']:
            shutil.copyfile(REPORTS/name,folder/('before_'+name))
        atomic(folder/'run.json',dict(pid=os.getpid(),start=stamp(),documents=[d['document_id'] for d,_ in todo],
                                      script_sha256=sha(Path(__file__))))
        status=Counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending=[pool.submit(recover,d,links,folder) for d,links in todo]
            for f in as_completed(pending):
                try:
                    status[f.result()]+=1
                except Exception as e:
                    print(repr(e))
                    status['internal_error']+=1
                atomic(folder/'progress.json',dict(counts=status,time=stamp()))
                if sum(status.values())%5==0:
                    summary()
        summary()
        atomic(folder/'end.json',dict(time=stamp(),counts=status))
        print(folder,status)
        if status['internal_error']:
            raise SystemExit(1)

if __name__=='__main__':
    main()
