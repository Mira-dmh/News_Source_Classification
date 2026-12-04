"""Follow real Fox live-news links starting from homepage + ORIGINAL TRAIN.

Uses public HTML only, with robots checks, caching and a two-second delay.
Never use validation/test as discovery seeds; all provided inputs are excluded
from the collection stopping count and again by the full curator afterwards.
"""
import argparse
import hashlib
import json
import random
import re
from collections import deque
from html import unescape
from urllib.parse import urljoin

from pipeline.curate_extra import ROOT, canonical_url, input_fields, read_csv, write_csv
from pipeline.scrape import DEFAULT_USER_AGENT, PoliteFetcher


def live_links(html, base):
    # Includes links embedded in JSON-LD article text as well as HTML hrefs.
    html = unescape(html).replace('\\/', '/').replace('\\"', '"')
    candidates = re.findall(r'(?:https?://(?:www\.)?foxnews\.com)?/live-news/[a-zA-Z0-9_-]+', html)
    result = set()
    for raw in candidates:
        url, source = canonical_url(urljoin(base, raw))
        if url.rsplit('/',1)[-1] not in {'feed','preview'}:
            result.add(url)
    return sorted(result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--max-pages',type=int,default=500)
    p.add_argument('--target-inputs',type=int,default=300)
    p.add_argument('--out',default='data/scraped/fox_live_20261204.csv')
    args=p.parse_args()
    seeds=[r['url'] for r in read_csv(ROOT/'data/splits/train.csv') if '/live-news/' in r['url']]
    random.Random(42).shuffle(seeds)
    queue=deque(['https://www.foxnews.com']+seeds)
    provided={input_fields(r['url'])[2] for r in read_csv(ROOT/'url_train.csv')}
    fetched=set(); queued=set(queue); records={}; novel=set(); audits=[]
    fetcher=PoliteFetcher(DEFAULT_USER_AGENT,delay=2,cache_dir=str(ROOT/'data/scraped/cache'),timeout=20,retries=1)
    fields=['url','source','lastmod','sitemap','discovery_url']
    output=ROOT/args.out
    while queue and len(fetched)<args.max_pages and len(novel)<args.target_inputs:
        url=queue.popleft();fetched.add(url)
        try:
            html=fetcher.get(url).decode('utf-8','replace')
            links=live_links(html,url)
            audits.append({'url':url,'status':'fetched','discovered_links':len(links)})
            for link in links:
                records.setdefault(link,{'url':link,'source':'fox','lastmod':'','sitemap':'','discovery_url':url})
                key=input_fields(link)[2]
                if key not in provided and len(key.split())>=3:
                    novel.add(key)
                if link not in queued:
                    # A discovered continuation takes priority, with a seed
                    # inserted periodically for topic diversity.
                    if len(fetched)%4:
                        queue.appendleft(link)
                    else:
                        queue.append(link)
                    queued.add(link)
        except Exception as e:
            audits.append({'url':url,'status':f'{type(e).__name__}: {e}','discovered_links':0})
        write_csv(output,sorted(records.values(),key=lambda r:r['url']),fields)
        write_csv(output.with_suffix('.fetch_log.csv'),audits,['url','status','discovered_links'])
        print(f'pages={len(fetched)} discovered_urls={len(records)} novel_inputs={len(novel)} queued={len(queue)} last={audits[-1]["status"]}',flush=True)
    output.with_suffix('.summary.json').write_text(json.dumps({'seed_source':'homepage and original train only',
        'seed_train_sha256':hashlib.sha256((ROOT/'data/splits/train.csv').read_bytes()).hexdigest(),
        'pages_attempted':len(fetched),'urls_discovered':len(records),'novel_model_inputs':len(novel),
        'remaining_queue':len(queue),'http_requests':fetcher.requests_made,'target':args.target_inputs,
        'scope':'Bounded crawl; no claim of exhaustive Fox archive coverage'},indent=2)+'\n')


if __name__=='__main__':
    main()
