"""Translate legacy 1-based, 144-dpi DocScope records to the live zero-based Agent format."""
import concurrent.futures
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import shutil

from PIL import Image, ImageStat
from agent.logging import sha, read, atomic, stamp
from agent.documents import Documents,validate_images
from .docscope import DATA, D, lines, jsonl

LIVE=DATA/'online'
INDEX=DATA/'col_index'
MODEL=Path('/media/data5/leizh/models/nemotron-colembed-vl-4b-v2')

def live_config():
    return {key:str(LIVE/name) for key,name in dict(data_dir='.',blocks='stage2_blocks_cache.jsonl',
        images_dir='images_1024',crop_root='visual_crops',captions='crop_captions.jsonl',samples='samples.json').items()}

def assets(doc):
    items=read(DATA/'inventory'/(doc+'.json'))
    images=LIVE/'images_1024'/doc
    crops=LIVE/'visual_crops'/doc
    for p in (images,crops):
        p.mkdir(parents=True,exist_ok=True)
    updates=[]
    for page in items['pages']:
        if set(page['issues'])-{'empty_page'}:
            raise RuntimeError((doc,page['page'],page['issues']))
        n=page['page']
        orig=Path(page['image']['path'])
        new=images/f'page_{n}.png'
        row=dict(page=n,source=page['source_page'],path=str(new),crops={},ocr_empty='empty_page' in page['issues'])
        if not new.is_file():
            if shutil.disk_usage(DATA).free<37*2**30:
                raise OSError("Low disk space")
            if sha(orig)!=page['image']['sha256']:
                raise ValueError('Source changed: '+str(orig))
            with Image.open(orig) as img:
                rgb=img.convert('RGB')
                rgb.thumbnail((1024,1024),Image.Resampling.LANCZOS)
                tmp=new.with_suffix('.tmp')
                rgb.save(tmp,'PNG',compress_level=3)
                tmp.rename(new)
        with Image.open(new) as img:
            row['size']=img.size
            if row['ocr_empty']:
                gray=img.convert('L')
                row['ink_fraction']=round(sum(gray.histogram()[:220])/(gray.width*gray.height),7)
            else:
                img.verify()
        row.update(sha256=sha(new),bytes=new.stat().st_size)
        for block,crop in page['crops'].items():
            source=Path(crop['path'])
            link=crops/(new.name+f'_b{block}'+source.suffix)
            if not link.is_symlink():
                link.symlink_to(source)
            if link.resolve()!=source or sha(source)!=crop['sha256']:
                raise ValueError(f'Invalid crop {link}')
            row['crops'][block]=str(source)
        updates.append(row)
    atomic(LIVE/'refs'/(doc+'.json'),updates)
    return sum(r['bytes'] for r in updates),[dict(doc_id=doc,**r) for r in updates if r['ocr_empty']]

def main():
    LIVE.mkdir(exist_ok=True,parents=True)
    lock=(LIVE/'build.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    split={r['id']:r for r in lines(DATA/'split.jsonl') if r['split']!='excluded'}
    qs={q['id']:q for q in read(D/'benchmark_ocr_aligned.json') if q['id'] in split}
    # Do not put labels, answers, evidence, exposure metadata, or validation cases in the rollout queue.
    samples=[dict(id=qid,doc_id=r['doc_id'],question=qs[qid]['question']) for qid,r in split.items()
             if r['split']=='train' and r['is_answerable']]
    wanted={r['doc_id'] for r in split.values()}
    assert len(wanted)==113 and len(samples)==288
    atomic(LIVE/'samples.json',samples)
    def blocks():
        for r in lines(D/'stage2_blocks_cache.jsonl'):
            d=r['doc_id']
            if d in wanted:
                n=r['page_num']-1
                yield dict(image_path=str(LIVE/'images_1024'/d/f'page_{n}.png'),doc_id=d,page=n,
                           original_page=r['page_num'],model=r['model'],dpi=r['dpi'],blocks=r['blocks'])
    jsonl(LIVE/'stage2_blocks_cache.jsonl',blocks())
    jsonl(LIVE/'crop_captions.jsonl',(r for r in lines(D/'crop_captions.jsonl') if r['doc_id'] in wanted))
    size=0
    blank=[]
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        for i,(n,issues) in enumerate(pool.map(assets,sorted(wanted)),1):
            size+=n
            blank.extend(issues)
            if i%5==0:
                print(stamp(),i,'documents',round(size/2**30,2),'GiB')
    docs=Documents(live_config(),sorted(wanted),max_cached=2)
    total=Counter()
    for d in sorted(wanted):
        doc=docs[d]
        validate_images(doc,1048576)
        refs=read(LIVE/'refs'/(d+'.json'))
        assert len(doc.pages)==len(refs)
        for p in refs:
            page=doc.pages[p['page']]
            assert page.index+1==p['source']
            assert {k:str(v.resolve()) for k,v in page.crops.items()}==p['crops']
            total.update(pages=1,blocks=len(page.blocks),crops=len(page.crops))
    atomic(LIVE/'build.json',dict(time=stamp(),documents=len(wanted),train_questions=len(samples),
        bytes=size,counts=total,empty=blank,hashes={name:sha(LIVE/name) for name in
        ['samples.json','stage2_blocks_cache.jsonl','crop_captions.jsonl']}))
    print(stamp(),'complete',total,len(blank),'empty',sum(b['ink_fraction']>.001 for b in blank),'nonblank with empty OCR')

if __name__=='__main__':
    main()
