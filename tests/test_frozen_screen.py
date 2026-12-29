"""Regression checks for frozen representations without loading neural weights."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import frozen_screen


class FrozenScreenTests(unittest.TestCase):
    def example(self):
        rng = np.random.default_rng(901)
        labels = np.repeat([0, 1], 30)
        features = rng.normal(size=(60, 8))
        features[:, 0] += labels * 5
        texts = [f'class {label} synthetic document {i}' for i, label in enumerate(labels)]
        return texts, labels, features

    def test_equal_scores_have_equal_ranks(self):
        self.assertEqual(frozen_screen.rank_scores(np.ones(5)).tolist(), [0.5] * 5)
        np.testing.assert_allclose(frozen_screen.rank_scores(np.array([0, 0, 2])), [0.25, 0.25, 1])

    def test_duplicate_groups_never_cross_folds(self):
        texts, labels, features = self.example()
        texts += ['  CLASS 0 SYNTHETIC document 0  ', texts[32]]
        labels = np.r_[labels, [0, 1]]
        features = np.vstack([features, features[0], features[32]])
        scores, details = frozen_screen.score_embeddings(texts, labels, features)
        self.assertEqual(details['fold_ids'][0], details['fold_ids'][-2])
        self.assertEqual(details['fold_ids'][32], details['fold_ids'][-1])
        self.assertTrue(all(item['overlap_groups'] == 0 for item in details['folds']))
        self.assertTrue(all(item >= 0 for item in details['fold_ids']))
        for name, score in scores.items():
            self.assertEqual(score.shape, labels.shape, name)
            self.assertTrue(np.all(np.isfinite(score)))
            self.assertTrue(np.all((score >= 0) & (score <= 1)))
        np.testing.assert_allclose(scores['frozen_combined'],
                                   (frozen_screen.rank_scores(scores['frozen_probe']) + scores['frozen_spectral']) / 2)

    def test_repeatable_and_non_mutating(self):
        texts, labels, features = self.example()
        original = features.copy()
        first, details = frozen_screen.score_embeddings(texts, labels, features)
        second, other = frozen_screen.score_embeddings(texts, labels, features)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
        np.testing.assert_array_equal(features, original)
        self.assertEqual(details, other)

    def test_insufficient_groups_and_nonfinite_features_are_rejected(self):
        texts, labels, features = self.example()
        with self.assertRaises(ValueError):
            frozen_screen.score_embeddings(['same'] * 60, labels, features)
        features[0, 0] = np.nan
        with self.assertRaises(ValueError):
            frozen_screen.score_embeddings(texts, labels, features)

    def test_reasons_explain_truncation_and_never_claim_poison_probability(self):
        texts, labels, features = self.example()
        with patch.object(frozen_screen, 'encode_texts', return_value=(features, {'truncated_row_indices': [0]})):
            scores, reasons = frozen_screen.frozen_scores(texts, labels, 'frozen_combined')
        self.assertEqual(len(scores), len(reasons))
        self.assertIn('超过256', reasons[0])
        self.assertNotIn('超过256', reasons[1])
        self.assertTrue(all('不是投毒概率' in reason for reason in reasons))


if __name__ == '__main__':
    unittest.main()
