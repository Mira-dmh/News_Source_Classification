import unittest

from pipeline.curate_extra import canonical_url, curate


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


if __name__ == "__main__":
    unittest.main()
