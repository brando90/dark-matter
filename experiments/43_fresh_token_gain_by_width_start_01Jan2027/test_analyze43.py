"""Synthetic checks for pairing, model fitting, uncertainty and width exclusion."""

from dataclasses import replace
from math import log, sqrt
from statistics import linear_regression, mean, variance
import unittest

from analyze43 import (
    REFERENCE_BODY, WIDTHS, Width, bootstrap_intervals, deletion_slopes, fit_models,
    leave_one_width_out, load_widths, noise_diagnostics, parse_summary,
)


def fixture(slope=0.020, noise_scales=(1, 1, 1, 1)):
    rows = []
    for index, (width, scale) in enumerate(zip(WIDTHS, noise_scales, strict=True)):
        body = REFERENCE_BODY * 2 ** index
        center = 0.015 + slope * index * log(2)
        gains = tuple(center + scale * noise for noise in (-0.003, -0.001, 0.001, 0.003))
        rows.append(Width(width, body, gains))
    return tuple(rows)


def receipt_fixture():
    widths = fixture()
    return {
        "ladder": [{"width": row.width, "body": row.body} for row in widths],
        "freshness": {
            "n": 16, "differences": [[-gain for gain in row.gains] for row in widths],
            "width_means": [-sum(row.gains) / 4 for row in widths],
        },
    }


class ReceiptTests(unittest.TestCase):
    def test_sign_and_pair_order(self):
        self.assertEqual(parse_summary(receipt_fixture()), fixture())

    def test_missing_start_rejected(self):
        data = receipt_fixture()
        data["freshness"]["differences"][1].pop()
        with self.assertRaisesRegex(ValueError, "four finite paired differences"):
            parse_summary(data)

    def test_nonfinite_start_rejected(self):
        data = receipt_fixture()
        data["freshness"]["differences"][1][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "four finite paired differences"):
            parse_summary(data)

    def test_width_order_rejected(self):
        data = receipt_fixture()
        data["ladder"].reverse()
        with self.assertRaisesRegex(ValueError, "four matched widths"):
            parse_summary(data)

    def test_inconsistent_pair_row_rejected(self):
        data = receipt_fixture()
        rows = data["freshness"]["differences"]
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(ValueError, "disagree with the archived width means"):
            parse_summary(data)

    def test_unpinned_receipt_rejected(self):
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            load_widths(b'{"different": "receipt"}')


class AnalysisTests(unittest.TestCase):
    def test_linear_gain_and_out_of_width_recovery(self):
        widths = fixture()
        constant, linear, _ = fit_models(widths)
        self.assertAlmostEqual(constant.intercept, 0.015 + 0.030 * log(2))
        self.assertAlmostEqual(linear.intercept, 0.015)
        self.assertAlmostEqual(linear.slope, 0.020)
        result = leave_one_width_out(widths)
        self.assertAlmostEqual(result["metrics"]["log_linear"]["width_mean_rmse"], 0)
        self.assertAlmostEqual(result["metrics"]["constant"]["width_mean_rmse"], 0.020 * log(2) * sqrt(20 / 9))
        self.assertAlmostEqual(result["metrics"]["log_linear"]["pair_rmse"], sqrt(5e-6))
        for fold in result["folds"]:
            self.assertEqual(fold["training_pairs"], 12)
            self.assertEqual(len(fold["training_widths"]), 3)
            self.assertNotIn(fold["width"], fold["training_widths"])

    def test_constant_gain_under_unequal_pair_noise(self):
        widths = fixture(slope=0, noise_scales=(1, 2, 3, 4))
        for weighted in (False, True):
            constant, linear, _ = fit_models(widths, weighted=weighted)
            self.assertAlmostEqual(constant.intercept, 0.015)
            self.assertAlmostEqual(linear.intercept, 0.015)
            self.assertAlmostEqual(linear.slope, 0)

    def test_target_mean_and_variance_cannot_leak_into_either_fit(self):
        widths = fixture(noise_scales=(1, 2, 3, 4))
        changed = widths[:2] + (replace(widths[2], gains=(0.1, 0.3, 0.2, 0.8)),) + widths[3:]
        for weighted in (False, True):
            original = leave_one_width_out(widths, weighted=weighted)["folds"][2]
            perturbed = leave_one_width_out(changed, weighted=weighted)["folds"][2]
            self.assertEqual(original["training_weight_fractions"], perturbed["training_weight_fractions"])
            for model in ("constant", "log_linear"):
                self.assertEqual(original[model]["prediction"], perturbed[model]["prediction"])
                self.assertNotEqual(original[model]["mean_error"], perturbed[model]["mean_error"])

    def test_inverse_variance_weights_and_zero_noise(self):
        widths = fixture(noise_scales=(1, 2, 2, 2))
        constant, linear, weights = fit_models(widths, weighted=True)
        for actual, expected in zip(weights, (4 / 7, 1 / 7, 1 / 7, 1 / 7), strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(constant.intercept, 0.015 + 0.020 * log(2) * 6 / 7)
        self.assertAlmostEqual(linear.slope, 0.020)

        zero = fixture(noise_scales=(0, 1, 1, 1))
        self.assertIsNone(fit_models(zero, weighted=True))
        result = leave_one_width_out(zero, weighted=True)
        self.assertIn("log_linear", result["folds"][0])
        self.assertTrue(all("log_linear" not in fold for fold in result["folds"][1:]))
        self.assertIsNone(result["metrics"])

    def test_slope_uncertainty_reflects_width_variance(self):
        widths = fixture()
        equal = noise_diagnostics(widths)
        expected_se = sqrt(variance(widths[0].gains) / (4 * 5 * log(2) ** 2))
        self.assertAlmostEqual(equal["pooled_slope_se"], expected_se)
        self.assertAlmostEqual(equal["width_specific_slope_se"], expected_se)

        unequal = noise_diagnostics(fixture(noise_scales=(4, 1, 1, 1)))
        self.assertAlmostEqual(unequal["max_to_min_sample_variance"], 16)
        self.assertGreater(unequal["width_specific_slope_se"], unequal["pooled_slope_se"])
        self.assertGreaterEqual(unequal["width_specific_welch_df"], 3)
        self.assertLess(unequal["width_specific_welch_df"], equal["width_specific_welch_df"])

    def test_deletions_keep_width_weights_and_seed_positions(self):
        clean = fixture(noise_scales=(0, 0, 0, 0))
        gains = clean[-1].gains
        widths = clean[:-1] + (replace(clean[-1], gains=gains[:3] + (gains[3] + 0.08,)),)
        result = deletion_slopes(widths)
        by_seed = {row["seed_index"]: row["slope"] for row in result["by_seed_index"]}
        by_start = {(row["width"], row["seed_index"]): row["slope"] for row in result["by_single_start"]}
        self.assertEqual(len(by_seed), 4)
        self.assertEqual(len(by_start), 16)
        self.assertAlmostEqual(by_seed[3], 0.020)
        self.assertAlmostEqual(by_start[(WIDTHS[-1], 3)], 0.020)
        self.assertAlmostEqual(by_start[(WIDTHS[-1], 0)], 0.020 + (0.08 / 3) * (1.5 / (5 * log(2))))
        self.assertAlmostEqual(by_start[(WIDTHS[0], 3)], 0.020 + (0.08 / 4) * (1.5 / (5 * log(2))))

    def test_all_deletion_errors_match_independent_equal_width_fits(self):
        widths = fixture(noise_scales=(4, 2, 1, 3))
        deletions = deletion_slopes(widths)
        for group, rows in deletions.items():
            for row in rows:
                with self.subTest(group=group, deletion=row):
                    x = [w.x for w in widths]
                    y = [
                        mean(g for i, g in enumerate(w.gains)
                             if i != row["seed_index"] or row.get("width", w.width) != w.width)
                        for w in widths
                    ]
                    squared = {"constant": [], "log_linear": []}
                    for i, observed in enumerate(y):
                        train_x = x[:i] + x[i + 1:]
                        train_y = y[:i] + y[i + 1:]
                        slope, intercept = linear_regression(train_x, train_y)
                        squared["constant"].append((mean(train_y) - observed) ** 2)
                        squared["log_linear"].append((intercept + slope * x[i] - observed) ** 2)
                    for model, errors in squared.items():
                        self.assertAlmostEqual(row["width_mean_rmse"][model], sqrt(mean(errors)))

    def test_positive_deletion_slope_can_predict_worse(self):
        widths = fixture(slope=0, noise_scales=(0, 0, 0, 0))
        endpoint = replace(widths[-1], gains=(0.015, 0.015, 0.015, 0.095))
        result = deletion_slopes(widths[:-1] + (endpoint,))
        for group in result.values():
            row = group[0]
            self.assertGreater(row["slope"], 0)
            errors = row["width_mean_rmse"]
            self.assertGreater(errors["log_linear"], errors["constant"])

    def test_bootstrap_keeps_widths_fixed_and_replays(self):
        clean = fixture(noise_scales=(0, 0, 0, 0))
        result = bootstrap_intervals(clean, draws=100)
        for bound in result["slope_ci95"]:
            self.assertAlmostEqual(bound, 0.020)
        for bound in result["mean_ci95"]:
            self.assertAlmostEqual(bound, 0.015 + 0.030 * log(2))

        noisy = fixture(noise_scales=(1, 2, 3, 4))
        first = bootstrap_intervals(noisy, draws=100)
        self.assertEqual(first, bootstrap_intervals(noisy, draws=100))
        self.assertLess(first["slope_ci95"][0], 0.020)
        self.assertGreater(first["slope_ci95"][1], 0.020)


if __name__ == "__main__":
    unittest.main()
