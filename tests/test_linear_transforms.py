"""Check serving/training parity and original-checkpoint compatibility."""
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from model import HashedLinearClassifier
from pipeline.linear import fit_linear


class LinearTransformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.texts = ["senate approves tax bill", "senate tax plan passes",
                     "border bill debate begins", "border tax vote today",
                     "best shopping deals today", "best summer shopping deals",
                     "watch live weather forecast", "watch weather update now"]
        cls.labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        cls.probe = ["senate bill", "best shopping deals", "unseen words completely",
                     "", "weather forecast now", "tax"]

    def test_all_transform_combinations_roundtrip(self):
        for scale, alpha in [(1, 0), (0.25, 0), (1, 1), (0.5, 0.25)]:
            with self.subTest(scale=scale, alpha=alpha):
                model = HashedLinearClassifier(num_buckets=256, vocab_buckets=128,
                                              shape_scale=scale, nb_alpha=alpha)
                # fit_linear compares exported PyTorch scores to sklearn scores.
                fit_linear(model, self.texts, self.labels, C=3)
                stream = io.BytesIO()
                torch.save(model.state_dict(), stream)
                stream.seek(0)
                restored = HashedLinearClassifier(num_buckets=256, vocab_buckets=128)
                restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
                self.assertEqual(model.predict(self.probe), restored.predict(self.probe))

    def test_original_serving_class_accepts_folded_weights(self):
        path = Path(__file__).resolve().parents[1] / "original_submission/model.py"
        spec = importlib.util.spec_from_file_location("original_model", path)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        model = HashedLinearClassifier(num_buckets=256, vocab_buckets=128,
                                      shape_scale=0.25, nb_alpha=1)
        fit_linear(model, self.texts, self.labels, C=10)
        old = original.HashedLinearClassifier(num_buckets=256, vocab_buckets=128)
        old.load_state_dict(model.state_dict(), strict=True)
        for text in self.probe:
            a = model(*model.collate([model.encode(text)]))
            b = old(*old.collate([old.encode(text)]))
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_invalid_settings_rejected(self):
        for args in [{"shape_scale": 0}, {"shape_scale": float("nan")}, {"nb_alpha": -1}]:
            with self.assertRaises(ValueError):
                HashedLinearClassifier(**args)

    def test_export_after_root_config_has_been_updated(self):
        from pipeline.tune_linear import checkpoint_bundle
        config = {"C": 3, "shape_scale": 0.5, "nb_alpha": 1.0}
        model = HashedLinearClassifier(shape_scale=0.5, nb_alpha=1.0)
        fit_linear(model, self.texts, self.labels, C=3)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "submission"
            checkpoint_bundle(model, config, target)
            spec = importlib.util.spec_from_file_location("exported_model", target / "model.py")
            exported = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(exported)
            restored = exported.Model()
            restored.load_state_dict(torch.load(target / "model.pt", weights_only=True), strict=True)
            self.assertEqual(model.predict(self.probe), restored.predict(self.probe))


if __name__ == "__main__":
    unittest.main()
