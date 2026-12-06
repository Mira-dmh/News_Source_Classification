"""Collect published Fox live-news URLs from the public Internet Archive CDX API.

Historical HTTP 200 metadata is URL-discovery evidence, not a claim that every
page is accessible today. Spot checks are separate. No archived bodies fetched.
"""
import argparse
import json
import urllib.parse
import urllib.request

from pipeline.curate_extra import ROOT, canonical_url, sha256, write_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit',type=int,default=10000)
    p.add_argument('--out',default='data/scraped/fox_live_archive_20261204.csv')
    args=p.parse_args()
    params=urllib.parse.urlencode({'url':'www.foxnews.com/live-news/*','output':'json',
        'filter':'statuscode:200','collapse':'urlkey','fl':'original,timestamp,statuscode',
        'limit':args.limit,'from':'2023','to':'2025'})
    url='https://web.archive.org/cdx/search/cdx?'+params
    cache=ROOT/'data/scraped/cache'/f'fox_live_wayback_limit{args.limit}.json'
    if not cache.exists():
        request=urllib.request.Request(url,headers={'User-Agent':'CIS5190-research/1.0 (public-index query)'})
        with urllib.request.urlopen(request,timeout=60) as response:
            cache.write_bytes(response.read())
    raw=json.loads(cache.read_text());assert raw[0]==['original','timestamp','statuscode']
    rows=[]
    for original,timestamp,status in raw[1:]:
        try:
            canonical,source=canonical_url(original)
        except ValueError:
            continue
        if source=='fox' and '/live-news/' in canonical and status=='200':
            rows.append({'url':canonical,'source':'fox','lastmod':'','sitemap':'',
                         'discovery_url':url,'archive_timestamp':timestamp,'archive_status':status})
    output=ROOT/args.out
    if output.exists():
        raise FileExistsError(output)
    write_csv(output,rows,['url','source','lastmod','sitemap','discovery_url','archive_timestamp','archive_status'])
    output.with_suffix('.summary.json').write_text(json.dumps({'query':url,'rows':len(rows),
        'index_rows':len(raw)-1,'limit_reached':len(raw)-1>=args.limit,'raw_response_sha256':sha256(cache),
        'output_sha256':sha256(output),'scope':'Historical 200-status URL discovery only; no article text downloaded'},indent=2)+'\n')
    print(f'DONE rows={len(rows)} index_rows={len(raw)-1} limit_reached={len(raw)-1>=args.limit}',flush=True)


if __name__=='__main__':
    main()
