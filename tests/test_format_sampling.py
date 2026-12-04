import unittest
from collections import Counter
from pipeline.curate_formats import matched_samples, stratum


class FormatSamplingTests(unittest.TestCase):
    def test_exact_proportions_unique_nested_and_seeded(self):
        train=[{'url':'https://www.foxnews.com/news/a'}, {'url':'https://www.foxnews.com/news/b'},
               {'url':'https://www.nbcnews.com/now/video/first-title-123456'}]
        pool=[{'url':f'https://www.foxnews.com/news/story-{i}'} for i in range(9)] + [
              {'url':f'https://www.nbcnews.com/now/video/story-{i:06}'} for i in range(7)]
        _, _, samples=matched_samples(pool,train)
        self.assertEqual(Counter(stratum(r['url']) for r in samples[3]), {'fox:article':6,'nbc:video:now':3})
        self.assertTrue({r['url'] for r in samples[1]} <= {r['url'] for r in samples[3]})
        self.assertEqual(samples, matched_samples(list(reversed(pool)), train)[2])

    def test_insufficient_pool_never_silently_oversamples(self):
        train=[{'url':'https://www.foxnews.com/live-news/live-story'}]
        with self.assertRaisesRegex(ValueError,'Insufficient'):
            matched_samples(train,train,ratios=(3,))


if __name__ == '__main__':
    unittest.main()
