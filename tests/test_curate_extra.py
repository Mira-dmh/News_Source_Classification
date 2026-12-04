import unittest

from pipeline.curate_extra import article_id, canonical_url, curate


def row(url, source):
    return {"url": url, "source": source, "lastmod": "2025-01-01"}


class ExtraDataTests(unittest.TestCase):
    def test_only_exact_official_hosts(self):
        for url in ["https://nbcnews.com.evil.test/news/story-rcna1", "https://fakenbcnews.com/news/story-rcna1",
                    "https://nbcnews.com@evil.test/news/story-rcna1", "https://user@nbcnews.com/news/story-rcna1",
                    "https://www.nbcnews.com:123/news/story-rcna1"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                canonical_url(url)
        self.assertEqual(canonical_url("http://NBCNEWS.COM/news/example-story-rcna1/?utm_source=x#top"),
                         ("https://www.nbcnews.com/news/example-story-rcna1", "nbc"))

    def test_duplicate_identity_cannot_leak_through_renamed_url(self):
        provided = [{"url": "https://www.nbcnews.com/news/original-story-title-rcna100"}]
        extras = [row("https://www.nbcnews.com/health/updated-story-title-rcna100", "nbc"),
                  row("https://www.nbcnews.com/news/updated-story-title-rcna101", "nbc")]
        kept, audit, _ = curate([("nbc", "test.csv", extras)], provided)
        self.assertEqual(kept, [])
        self.assertTrue(all(r["reason"] == "provided_data_overlap_component" for r in audit))

    def test_same_title_across_labels_is_quarantined(self):
        sources = [(s, s+".csv", [row(url, s)]) for s, url in [
            ("fox", "https://www.foxnews.com/news/senate-approves-tax-bill"),
            ("nbc", "https://www.nbcnews.com/politics/senate-approves-tax-bill-rcna123")]]
        kept, audit, summary = curate(sources, [])
        self.assertEqual(kept, [])
        self.assertEqual(summary["conflicting_label_components"], 1)
        self.assertTrue(all(r["reason"] == "conflicting_labels_same_input" for r in audit))

    def test_bad_labels_rejected_and_duplicates_removed(self):
        base = row("https://www.nbcnews.com/news/valid-article-headline-rcna123", "nbc")
        duplicate = dict(base, url=base["url"]+"?tracking=1")
        wrong = dict(base, url=base["url"].replace("123", "456"), label="FoxNews")
        page = row("https://www.nbcnews.com/video/a-video-about-news-123456", "nbc")
        kept, audit, _ = curate([("nbc", "test.csv", [base, duplicate, wrong, page])], [])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["label_id"], 1)
        self.assertEqual([r["reason"] for r in audit], ["retained", "duplicate_canonical_url", "label_mismatch", "non_article_path"])

    def test_reviewed_bad_page_also_excludes_article_alias(self):
        rejected = [{"url": "https://www.nbcnews.com/news/old-article-title-rcna123", "reason": "homepage_canonical"}]
        extras = [row("https://www.nbcnews.com/news/new-article-title-rcna123", "nbc")]
        kept, audit, _ = curate([("nbc", "test.csv", extras)], [], rejected)
        self.assertEqual(kept, [])
        self.assertEqual(audit[0]["reason"], "reviewed_page_exclusion")

    def test_media_ids_exclude_renamed_holdout_and_gallery_aliases(self):
        provided = [{"url": "https://www.nbcnews.com/now/video/old-video-story-123456789"},
                    {"url": "https://www.nbcnews.com/slideshow/old-gallery-story-ncsl1234"}]
        extras = [row("https://www.nbcnews.com/nightly-news/video/new-video-story-123456789", "nbc"),
                  row("https://www.nbcnews.com/mach/science/new-gallery-story-n1234", "nbc"),
                  row("https://www.nbcnews.com/dateline/video/completely-different-video-story-987654321", "nbc")]
        kept, audit, _ = curate([("nbc", "media.csv", extras)], provided, allow_media=True)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["article_id"], "nbc:video:987654321")
        self.assertEqual([r["reason"] for r in audit[:2]], ["provided_data_overlap_component"] * 2)
        self.assertEqual(article_id(provided[1]["url"]), "nbc:legacy:1234")

    def test_media_still_requires_a_meaningful_slug_and_label(self):
        extras = [row("https://www.nbcnews.com/video/123456789", "nbc"),
                  dict(row("https://www.nbcnews.com/now/video/a-valid-video-headline-123456789", "nbc"), label_id=0)]
        kept, audit, _ = curate([("nbc", "media.csv", extras)], [], allow_media=True)
        self.assertEqual(kept, [])
        self.assertEqual(audit[1]["reason"], "label_mismatch")

    def test_fox_archive_api_and_preview_urls_are_not_training_pages(self):
        urls=['https://www.foxnews.com/live-news/feed/content/real-headline-words.json',
              'https://www.foxnews.com/live-news/real-headline-words/preview',
              'https://www.foxnews.com/live-news/real-headline-words.amp',
              'https://www.foxnews.com/live-news/real-headline-words']
        kept,audit,_=curate([('fox','archive.csv',[row(u,'fox') for u in urls])],[],allow_media=True)
        self.assertEqual([r['url'] for r in kept],urls[-1:])
        self.assertTrue(all(r['reason']=='non_content_live_path' for r in audit[:3]))


if __name__ == "__main__":
    unittest.main()
