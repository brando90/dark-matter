"""Compare models of paired fresh-token gain using the archived Experiment 41 receipt."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import fsum, isclose, isfinite, log, sqrt
from pathlib import Path
from random import Random
from statistics import mean, quantiles, variance
import subprocess
import sys


SOURCE_COMMIT = "75e51776fa4c49484aa6031bbaf0ae522fac35a2"
SOURCE_PATH = "experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/out/summary.json"
SOURCE_SHA256 = "34376556a0aa7f2658b9bf0a6a9482dfb95dc24406cf15e5ef50e254163b5d14"
WIDTHS = (896, 960, 1024, 1088)
STARTS = 4
REFERENCE_BODY = 200_000_000
MARGIN = 0.030
T_CRITICAL_DF3 = 3.182446305284263
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 43000101


@dataclass(frozen=True)
class Width:
    width: int
    body: int
    gains: tuple[float, ...]

    @property
    def x(self) -> float:
        return log(self.body / REFERENCE_BODY)


@dataclass(frozen=True)
class Fit:
    intercept: float
    slope: float

    def predict(self, x: float) -> float:
        return self.intercept + self.slope * x


def read_receipt(path: Path | None) -> bytes:
    if path == Path("-"):
        return sys.stdin.buffer.read()
    if path is not None:
        return path.read_bytes()
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["git", "--no-lazy-fetch", "show", f"{SOURCE_COMMIT}:{SOURCE_PATH}"],
        cwd=root, capture_output=True, check=False,
    )
    if result.returncode:
        raise ValueError("Pinned receipt unavailable in local Git. Use --receipt with the exact archived JSON.")
    return result.stdout


def parse_summary(summary: dict) -> tuple[Width, ...]:
    freshness = summary["freshness"]
    large = summary["ladder"][-len(WIDTHS):]
    differences = freshness["differences"]
    if (tuple(row["width"] for row in large) != WIDTHS
            or len(differences) != len(WIDTHS) or freshness["n"] != len(WIDTHS) * STARTS):
        raise ValueError("Expected exactly four matched widths and 16 starts")

    widths = []
    for row, values in zip(large, differences, strict=True):
        if len(values) != STARTS or not all(isfinite(value) for value in values):
            raise ValueError("Expected four finite paired differences per width")
        if row["body"] <= 0 or (widths and row["body"] <= widths[-1].body):
            raise ValueError("Body parameter counts must be positive and increasing")
        widths.append(Width(row["width"], row["body"], tuple(-value for value in values)))
    if not all(
        isclose(-mean(row.gains), registered_mean, rel_tol=0, abs_tol=1e-12)
        for row, registered_mean in zip(widths, freshness["width_means"], strict=True)
    ):
        raise ValueError("Paired differences disagree with the archived width means")
    return tuple(widths)


def load_widths(receipt: bytes) -> tuple[Width, ...]:
    if sha256(receipt).hexdigest() != SOURCE_SHA256:
        raise ValueError("Experiment 41 receipt checksum mismatch")
    return parse_summary(json.loads(receipt))


def slope_coefficients(x: tuple[float, ...], weights: tuple[float, ...]) -> tuple[float, ...]:
    center = fsum(a * w for a, w in zip(x, weights, strict=True)) / fsum(weights)
    scale = fsum(w * (a - center) ** 2 for a, w in zip(x, weights, strict=True))
    return tuple(w * (a - center) / scale for a, w in zip(x, weights, strict=True))


def fit_models(widths: tuple[Width, ...], *, weighted: bool = False) -> tuple[Fit, Fit, tuple[float, ...]] | None:
    if weighted:
        variances = tuple(variance(row.gains) / len(row.gains) for row in widths)
        if min(variances) == 0:
            return None
        weights = tuple(1 / v for v in variances)
    else:
        weights = (1.0,) * len(widths)

    total = fsum(weights)
    weights = tuple(w / total for w in weights)
    x = tuple(row.x for row in widths)
    y = tuple(mean(row.gains) for row in widths)
    x_bar = fsum(a * w for a, w in zip(x, weights, strict=True))
    y_bar = fsum(b * w for b, w in zip(y, weights, strict=True))
    slope = fsum(c * b for c, b in zip(slope_coefficients(x, weights), y, strict=True))
    return Fit(y_bar, 0.0), Fit(y_bar - slope * x_bar, slope), weights


def leave_one_width_out(widths: tuple[Width, ...], *, weighted: bool = False) -> dict:
    folds = []
    for index, target in enumerate(widths):
        training = widths[:index] + widths[index + 1:]
        models = fit_models(training, weighted=weighted)
        fold = {
            "width": target.width, "training_widths": [row.width for row in training],
            "observed_mean": mean(target.gains), "training_pairs": sum(len(row.gains) for row in training),
        }
        if models is not None:
            constant, linear, weights = models
            fold["training_weight_fractions"] = weights
            for name, model in (("constant", constant), ("log_linear", linear)):
                prediction = model.predict(target.x)
                fold[name] = {
                    "prediction": prediction,
                    "mean_error": prediction - mean(target.gains),
                    "pair_squared_error_sum": fsum((prediction - gain) ** 2 for gain in target.gains),
                }
        folds.append(fold)

    metrics = None
    if all("constant" in fold for fold in folds):
        pair_count = sum(len(row.gains) for row in widths)
        metrics = {
            name: {
                "width_mean_rmse": sqrt(mean(fold[name]["mean_error"] ** 2 for fold in folds)),
                "pair_rmse": sqrt(fsum(fold[name]["pair_squared_error_sum"] for fold in folds) / pair_count),
            }
            for name in ("constant", "log_linear")
        }
    return {"folds": folds, "metrics": metrics}


def bootstrap_intervals(widths: tuple[Width, ...], *, draws: int = BOOTSTRAP_DRAWS) -> dict:
    rng = Random(BOOTSTRAP_SEED)
    coefficients = slope_coefficients(tuple(row.x for row in widths), (1.0,) * len(widths))
    centers, slopes = [], []
    for _ in range(draws):
        resampled_means = [
            fsum(row.gains[rng.randrange(len(row.gains))] for _ in row.gains) / len(row.gains)
            for row in widths
        ]
        centers.append(fsum(resampled_means) / len(widths))
        slopes.append(fsum(c * m for c, m in zip(coefficients, resampled_means, strict=True)))
    center_quantiles = quantiles(centers, n=40, method="inclusive")
    slope_quantiles = quantiles(slopes, n=40, method="inclusive")
    return {
        "draws": draws, "seed": BOOTSTRAP_SEED,
        "mean_ci95": [center_quantiles[0], center_quantiles[-1]],
        "slope_ci95": [slope_quantiles[0], slope_quantiles[-1]],
    }


def deletion_slopes(widths: tuple[Width, ...]) -> dict:
    """Keep widths equally weighted for both fitting and prediction after deletion."""
    def diagnostics(sample: tuple[Width, ...]) -> dict:
        metrics = leave_one_width_out(sample)["metrics"]
        return {
            "slope": fit_models(sample)[1].slope,
            "width_mean_rmse": {name: values["width_mean_rmse"] for name, values in metrics.items()},
        }

    by_index = []
    by_start = []
    for seed in range(STARTS):
        reduced = tuple(replace(row, gains=row.gains[:seed] + row.gains[seed + 1:]) for row in widths)
        by_index.append({"seed_index": seed, **diagnostics(reduced)})
        for index, row in enumerate(widths):
            single = widths[:index] + (reduced[index],) + widths[index + 1:]
            by_start.append({"width": row.width, "seed_index": seed, **diagnostics(single)})
    return {"by_seed_index": by_index, "by_single_start": by_start}


def noise_diagnostics(widths: tuple[Width, ...]) -> dict:
    x = tuple(row.x for row in widths)
    coefficients = slope_coefficients(x, (1.0,) * len(widths))
    variances = [variance(row.gains) for row in widths]
    degrees = [len(row.gains) - 1 for row in widths]
    pooled_variance = fsum(v * df for v, df in zip(variances, degrees, strict=True)) / sum(degrees)
    terms = [c ** 2 / len(row.gains) for c, row in zip(coefficients, widths, strict=True)]
    contributions = [a * v for a, v in zip(terms, variances, strict=True)]
    slope_variance = fsum(contributions)
    denominator = fsum(v ** 2 / df for v, df in zip(contributions, degrees, strict=True))
    return {
        "max_to_min_sample_variance": max(variances) / min(variances) if min(variances) > 0 else None,
        "pooled_slope_se": sqrt(pooled_variance * fsum(terms)),
        "width_specific_slope_se": sqrt(slope_variance),
        "width_specific_welch_df": slope_variance ** 2 / denominator if denominator > 0 else None,
    }


def analyze(widths: tuple[Width, ...]) -> dict:
    estimates = []
    for row in widths:
        center, sd = mean(row.gains), sqrt(variance(row.gains))
        se = sd / sqrt(len(row.gains))
        half_width = T_CRITICAL_DF3 * se
        estimates.append({
            "width": row.width, "body": row.body, "pairs": len(row.gains), "mean": center,
            "paired_sd": sd, "paired_se": se, "paired_t_ci95": [center - half_width, center + half_width],
        })

    models = {}
    for name, weighted in (("equal_width", False), ("inverse_variance", True)):
        fit = fit_models(widths, weighted=weighted)
        full_fit = None
        if fit is not None:
            constant, linear, weights = fit
            full_fit = {
                "constant": asdict(constant), "log_linear": asdict(linear), "weight_fractions": weights,
                "log_linear_endpoint_change": linear.slope * (widths[-1].x - widths[0].x),
            }
        models[name] = {"full_fit": full_fit, "leave_one_width_out": leave_one_width_out(widths, weighted=weighted)}

    return {
        "source": {"commit": SOURCE_COMMIT, "path": SOURCE_PATH, "sha256": SOURCE_SHA256},
        "design": {
            "paired_gain": "repeat minus fresh", "units": "reference nats", "widths": len(widths),
            "pairs": sum(len(row.gains) for row in widths), "schedule_steps": 480, "shared_steps": 160,
            "log_reference_body": REFERENCE_BODY, "registered_margin_nats": MARGIN,
            "registered_h41b_decision": "supported for this schedule", "exploratory": True,
        },
        "width_estimates": estimates, "models": models, "paired_bootstrap": bootstrap_intervals(widths),
        "deletion_slopes": deletion_slopes(widths), "noise_diagnostics": noise_diagnostics(widths),
    }


def rounded(value):
    """Stabilize the JSON receipt across minor differences in floating-point arithmetic."""
    if isinstance(value, float):
        return round(value, 12) + 0.0
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, help="use a byte-identical source JSON file or - for stdin")
    parser.add_argument("--check", type=Path, help="verify a saved output instead of printing JSON")
    args = parser.parse_args()
    try:
        summary = analyze(load_widths(read_receipt(args.receipt)))
        output = json.dumps(rounded(summary), indent=2, allow_nan=False) + "\n"
        if args.check is None:
            print(output, end="")
        elif output != args.check.read_text():
            raise ValueError("Saved analysis differs from recomputation")
        else:
            print("Verified archived receipt and reproduced Experiment 43 summary.")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
