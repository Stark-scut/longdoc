"""Audit local DocScope v1 and partition dev documents before any rollout."""
import csv
from collections import Counter, defaultdict
import concurrent.futures
import fcntl
import json
from pathlib import Path
import random
import re
import subprocess
import time
from PIL import Image
from agent.logging import atomic, sha, read, stamp

R = Path(__file__).resolve().parents[2]
W = R.parent
D = W/'aaai_commit/DocScope'
M = W/'aaai_commit/data/mmlongbench'
O = R/'output/cn5_p0_20261215'
DATA = O/'data/docscope'
AUDIT = R/'output/agent/rl_design_audit'
SEED = 20261215

def lines(path):
    with path.open() as f:
        yield from map(json.loads,f)

def jsonl(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        for row in records:
            print(json.dumps(row,ensure_ascii=False),file=f)
    tmp.replace(path)

def parse_pdf(path):
    info=subprocess.run(['pdfinfo','-f','1','-l','5000',str(path)],stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,timeout=120,text=True,errors='replace')
    sizes={int(n):[float(w)*2,float(h)*2] for n,w,h in re.findall(r'Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)',info.stdout)}
    for n,angle in re.findall(r'Page\s+(\d+) rot:\s+(-?\d+)',info.stdout):
        if int(angle)%180:
            sizes[int(n)].reverse()
    match=re.search(r'^Pages:\s+(\d+)',info.stdout,re.M)
    if not match:
        print('pdfinfo failed, trying PDFium', path, info.stderr[:200])
        code=('import pypdfium2 as pdf,sys,json; doc=pdf.PdfDocument(sys.argv[1]); '
              'print(json.dumps([doc.get_page_size(i) for i in range(len(doc))]))')
        raw=subprocess.check_output(['/media/data4/leizh/anaconda3/envs/paddleocr_vl18/bin/python',
                                     '-B','-c',code,str(path)],timeout=120)
        return {i:[w*2,h*2] for i,(w,h) in enumerate(json.loads(raw),1)}
    count=int(match[1])
    if count!=len(sizes):
        raise ValueError((path,count,len(sizes)))
    return sizes

def norm(text):
    return ' '.join(re.findall(r'\w+',text.casefold()))

def image_record(path):
    with Image.open(path) as img:
        size=img.size
        img.verify()
    return dict(path=str(path),size=size,sha256=sha(path),bytes=path.stat().st_size)

def assets():
    pages=defaultdict(dict)
    crops=defaultdict(list)
    for r in lines(D/'stage2_blocks_cache.jsonl'):
        d,n=r['doc_id'],r['page_num']
        assert r['dpi']==144 and r['model']=='PaddleOCR-VL-1.5' and n not in pages[d]
        assert Path(r['image_path']).parts[-3:]==(d,'144dpi',f'page_{n:04d}.png')
        pages[d][n]=r['blocks']
    for c in lines(D/'visual_crops_manifest.jsonl'):
        crops[c['doc_id'],c['source_page']].append(c)
    def scan(pdf):
        doc=pdf.stem
        out=DATA/'inventory'/(doc+'.json')
        if out.exists():
            return read(out)
        sizes=parse_pdf(pdf)
        rows=[]
        for n,shape in sizes.items():
            path=D/'page_cache'/doc/'144dpi'/f'page_{n:04d}.png'
            bad=[]
            blocks=pages[doc].get(n)
            if blocks is None:
                bad.append("ocr_missing")
            elif not blocks:
                bad.append("empty_page")
            lookup={b['block_id']:b for b in blocks or []}
            if len(lookup)!=len(blocks or []):
                bad.append("duplicate_block")
            page={}
            try:
                page=image_record(path)
                w,h=page['size']
                if max(abs(w-shape[0]),abs(h-shape[1]))>2:
                    bad.append("image_size")
                for b in lookup.values():
                    x,y,u,v=b['bbox']
                    if not (-2<=x<u<=w+2 and -2<=y<v<=h+2):
                        bad.append("block_bbox")
            except (OSError,ValueError,SyntaxError) as e:
                bad.append("page_image")
            images={}
            for c in crops[doc,n]:
                block=c['block_id']
                cp=D/'visual_crops'/doc/Path(c['crop_path']).name
                if not (c['internal_page']==n-1 and Path(c['page_image']).name==path.name and
                        cp.stem==path.stem+f"_b{block}" and block in lookup and
                        c['source_bbox']==lookup[block]['bbox'] and c['label']==lookup[block]['label'] and
                        c['elem_id']==f"p{n-1}_b{block}" and block not in images):
                    bad.append("crop_map")
                try:
                    rec=image_record(cp)
                    if rec['size']!=(c['crop_width'],c['crop_height']) or rec['bytes']!=c['crop_bytes']:
                        bad.append('crop_size')
                    images[block]=dict(**rec,bbox=c['crop_bbox'])
                except (OSError,SyntaxError):
                    bad.append("crop_image")
            if set(images)!={i for i,b in lookup.items() if b['label'] in ('chart','image')}:
                bad.append('missing_or_extra_crop')
            rows.append(dict(page=n-1,source_page=n,pdf_144dpi=shape,image=page,blocks=len(lookup),
                             crops=images,issues=sorted(set(bad))))
        data=dict(doc_id=doc,pdf=str(pdf),sha256=sha(pdf),pages=rows,
                  extra_ocr=sorted(set(pages[doc])-set(sizes)))
        atomic(out,data)
        return data
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        inventory={}
        for i,entry in enumerate(pool.map(scan,sorted((D/'pdfs').glob("*.pdf")))):
            inventory[entry['doc_id']]=entry
            if i%20==0:
                print(stamp(),"inventory",i+1)
    return inventory

def doc_text(path,legacy):
    docs=defaultdict(set)
    for row in lines(path):
        d=row['doc_id'] if legacy else Path(row['image_path']).parent.name
        for block in row["blocks"]:
            s=norm(block.get('content') or '')
            if len(s)>60:
                docs[d].add(s)
    return docs

def duplicates(inventory):
    groups=defaultdict(list)
    for doc,v in inventory.items():
        groups[v["sha256"]].append(doc)
    for path in sorted((M/'documents').glob('*.pdf')):
        groups[sha(path)].append("mml/"+path.stem)
    pdf=[v for v in groups.values() if len(v)>1]
    texts=doc_text(D/'stage2_blocks_cache.jsonl',True)
    texts.update({'mml/'+k:v for k,v in doc_text(M/'stage2_blocks_cache.jsonl',False).items()})
    near=[]
    for a in inventory:
        for b in texts:
            if (b in inventory and b<=a) or min(len(texts[a]),len(texts[b]))<10:
                continue
            common=len(texts[a]&texts[b])
            coef=common/min(len(texts[a]),len(texts[b]))
            if coef>=.5:
                near.append(dict(a=a,b=b,shared=common,containment=coef))
    return dict(pdf_sha256=pdf,ocr_containment_ge_half=near)

def partition(inventory):
    raw=read(D/'benchmark.json')
    aligned={r['id']:r for r in read(D/'benchmark_ocr_aligned.json')}
    def table(name):
        with (AUDIT/('docscope_legacy_'+name+'.csv')).open(encoding='utf-8-sig') as f:
            return {x['id']:x for x in csv.DictReader(f)}
    exposure=table('exposure')
    pilot=table('pilot_pool')
    assert len(raw)==len(exposure)==1124 and len(aligned)==989 and len(pilot)==67
    duplicate=duplicates(inventory)
    excluded={k for g in duplicate['pdf_sha256'] for k in g}
    excluded.update(k for pair in duplicate['ocr_containment_ge_half'] for k in (pair['a'],pair['b']))
    mml={norm(q['question']) for q in read(M/'samples.json')}
    freq=Counter(norm(q['question']) for q in raw)
    split_map=defaultdict(set)
    for r in raw:
        split_map[r['pdf']['doc_id_str']].add(r['split'])
    candidates=[r for r in exposure.values() if int(r['candidate_dev_unshared'])]
    assert len(candidates)==351
    # Keep all 11 unseen documents and a fixed, randomly sampled seen stratum for validation.
    unseen=sorted({r['doc_id'] for r in candidates if not int(r['doc_seen_old_sft'])})
    seen=sorted({r['doc_id'] for r in candidates if int(r['doc_seen_old_sft'])})
    validation=set(unseen+random.Random(SEED).sample(seen,6))
    seen_questions=set()
    results=[]
    for q in raw:
        key=q['id']
        d=q['pdf']['doc_id_str']
        e=exposure[key]
        assert d==e['doc_id'] and q['split']==e['split']
        reason=None
        if q['split']!='dev':
            reason='test'
        elif 'test' in split_map[d]:
            reason='shared_test_doc'
        elif key not in aligned:
            reason='not_fully_aligned'
        elif d in excluded:
            reason='duplicate_document_review'
        elif norm(q['question']) in mml or freq[norm(q['question'])]>1:
            reason='duplicate_question_review'
        if not reason:
            assert int(e['candidate_dev_unshared']) and norm(q['question']) not in seen_questions
            seen_questions.add(norm(q['question']))
        split='excluded' if reason else ('validation' if d in validation else 'train')
        results.append(dict(id=key,doc_id=d,split=split,reason=reason,is_answerable=bool(int(e['is_answerable'])),
                            gold_count=int(e['n_gold_pages']),old_sft_doc=bool(int(e['doc_seen_old_sft'])),
                            old_reasoner_rows=int(e['old_reasoner_rows']),old_locator_rows=int(e['old_locator_rows']),
                            pilot=key in pilot))
    stats={}
    for split in ('train','validation','excluded'):
        rows=[r for r in results if r['split']==split]
        stats[split]=dict(total=len(rows),docs=len({r['doc_id'] for r in rows}),
                          old_sft_documents=len({r['doc_id'] for r in rows if r['old_sft_doc']}),
                          pilot=sum(r['pilot'] for r in rows),
                          old_reasoner_questions=sum(r['old_reasoner_rows']>0 for r in rows),
                          old_locator_questions=sum(r['old_locator_rows']>0 for r in rows),
                          old_either_questions=sum(bool(r['old_reasoner_rows'] or r['old_locator_rows']) for r in rows),
                          counts=Counter(r['reason'] or ('global_unanswerable' if not r['is_answerable'] else
                                         'single' if r['gold_count']==1 else 'multi') for r in rows))
    pages=[p for d in inventory.values() for p in d['pages']]
    stats.update(seed=SEED,duplicates=duplicate,unseen_validation=unseen,pages=len(pages),
                 crops=sum(len(p['crops']) for p in pages),issues=Counter(x for p in pages for x in p['issues']),
                 hashes={str(path):sha(path) for path in [D/'benchmark.json',D/'benchmark_ocr_aligned.json',
                     D/'stage2_blocks_cache.jsonl',D/'visual_crops_manifest.jsonl',D/'benchmark_ocr_alignment_report.json',
                     *sorted(AUDIT.glob('docscope_legacy*.csv')),M/'samples.json']})
    jsonl(DATA/'split.jsonl',results)
    jsonl(DATA/'page_issues.jsonl',(dict(doc_id=d['doc_id'],**p) for d in inventory.values() for p in d['pages'] if p['issues']))
    atomic(DATA/'split_report.json',stats)
    print(stats)

if __name__=='__main__':
    DATA.mkdir(exist_ok=True,parents=True)
    with (DATA/'inventory.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        partition(assets())
