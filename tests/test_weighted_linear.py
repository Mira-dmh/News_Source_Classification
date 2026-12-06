import unittest

import numpy as np
import torch

from model import HashedLinearClassifier
from pipeline.linear import fit_linear
from pipeline.weighted_linear import fit_weighted


class WeightedLinearTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.texts = ['senate passes tax bill', 'senate tax plan today', 'border bill debate now',
                      'best shopping deals today', 'summer shopping deals arrive', 'watch weather update now']
        self.labels = np.array([0, 0, 0, 1, 1, 1])
        self.probe = ['senate tax bill', 'best shopping weather', 'unseen words completely', '']

    def make(self):
        return HashedLinearClassifier(num_buckets=512, vocab_buckets=256, shape_scale=.125)

    def scores(self, model):
        with torch.no_grad():
            logits = model(*model.collate([model.encode(t) for t in self.probe]))
        return (logits[:, 1]-logits[:, 0]).numpy()

    def test_default_is_exactly_the_existing_training_algorithm(self):
        a,b=self.make(),self.make()
        fit_linear(a,self.texts,self.labels,C=3)
        fit_weighted(b,self.texts,self.labels,C=3)
        np.testing.assert_array_equal(self.scores(a),self.scores(b))
        for key in a.state_dict():
            torch.testing.assert_close(a.state_dict()[key],b.state_dict()[key],rtol=0,atol=0)

    def test_integer_weights_agree_with_repeated_training_rows(self):
        repeats=np.array([2,1,3,2,1,3])
        a,b=self.make(),self.make()
        fit_linear(a,np.repeat(self.texts,repeats).tolist(),np.repeat(self.labels,repeats),C=3)
        fit_weighted(b,self.texts,self.labels,C=3,sample_weight=repeats,statistics_weight=repeats)
        np.testing.assert_allclose(self.scores(a),self.scores(b),rtol=1e-3,atol=1e-3)
        torch.testing.assert_close(a.idf,b.idf,rtol=0,atol=0)

    def test_merged_sample_weight_api_matches_weighted_trainer(self):
        """Chenran's diagnosis can weight extras without losing shape transforms."""
        weights=np.array([1., .3, 1., 1., .3, .3])
        a,b=self.make(),self.make()
        fit_linear(a,self.texts,self.labels,C=3,sample_weight=weights)
        fit_weighted(b,self.texts,self.labels,C=3,sample_weight=weights)
        np.testing.assert_allclose(self.scores(a),self.scores(b),rtol=1e-6,atol=1e-6)

    def test_bad_weights_rejected(self):
        for weights in [[1],[-1]*6,[float('nan')]*6,[0]*6]:
            with self.subTest(weights=weights),self.assertRaises(ValueError):
                fit_weighted(self.make(),self.texts,self.labels,sample_weight=weights)


if __name__=='__main__':
    unittest.main()
