"""Deterministic metadata spot checks for newly collected media, not full coverage."""
import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone

from pipeline.audit_extra_pages import CanonicalParser
from pipeline.curate_extra import ROOT, article_id, canonical_url, curate, input_fields, read_csv, write_csv
from pipeline.curate_formats import stratum
from pipeline.scrape import DEFAULT_USER_AGENT, PoliteFetcher, extract_headline


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=['nbc','fox'],required=True)
    p.add_argument('--count',type=int,default=2)
    args=p.parse_args()
    source=args.source
    paths=([f'data/scraped/nbc_{kind}_20261204.csv' for kind in ['video','slideshow']]+['data/scraped/nbc_links.csv']
           if source=='nbc' else ['data/scraped/fox_live_20261204.csv','data/scraped/fox_live_archive_20261204.csv'])
    raw=[(source,path,read_csv(ROOT/path)) for path in paths]
    pool,_,_=curate(raw,read_csv(ROOT/'url_train.csv'),allow_media=True)
    groups=defaultdict(list)
    for r in pool:
        key=stratum(r['url'])
        if '/nightly-news-netcast/' in r['url']:
            key='nbc:video:nightly-news-netcast'
        if ':video:' in key or key.endswith(':live') or key.endswith(':slideshow'):
            if key not in {'nbc:video:other','nbc:video:news'}:
                groups[key].append(r)
    rng=random.Random(42);sample=[r for k in sorted(groups) for r in rng.sample(groups[k],min(args.count,len(groups[k])))]
    f=PoliteFetcher(DEFAULT_USER_AGENT,delay=2,cache_dir=str(ROOT/'data/scraped/cache'),timeout=20,retries=1)
    checks=[]
    output=ROOT/f'data/scraped/{source}_media_page_checks_20261204.csv'
    for r in sample:
        check={'url':r['url'],'source':source,'stratum':stratum(r['url']),'headline':'','canonical_url':'','status':'','checked_utc':''}
        try:
            html=f.get(r['url']).decode('utf-8','replace');parser=CanonicalParser();parser.feed(html)
            check['headline']=extract_headline(html);check['canonical_url']=parser.canonical
            canon,found_source=canonical_url(parser.canonical)
            match=canon==r['url'] or (article_id(canon) and article_id(canon)==r['article_id']) or input_fields(canon)[2]==r['input_key']
            check['status']='ok' if check['headline'] and found_source==source and match else 'needs_review'
        except Exception as e:
            check['status']=f'{type(e).__name__}: {e}'
        check['checked_utc']=datetime.now(timezone.utc).isoformat();checks.append(check)
        write_csv(output,checks,list(check))
        print(f'{len(checks)}/{len(sample)} {check["stratum"]}: {check["status"]}',flush=True)
    output.with_suffix('.json').write_text(json.dumps({'scope':'Metadata spot check, not full corpus page verification',
        'seed':42,'n':len(checks),'status_counts':dict(Counter(c['status'] for c in checks)),
        'http_requests':f.requests_made},indent=2)+'\n')


if __name__=='__main__':
    main()
