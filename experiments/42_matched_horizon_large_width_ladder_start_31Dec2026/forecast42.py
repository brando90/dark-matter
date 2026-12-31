"""Freeze step-14976 forecasts from only the 24 fitting-start losses."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

from design42 import FINAL_STEP, FIT_WIDTHS, STARTS, TARGET_WIDTHS, WIDTHS

ROOT = Path(__file__).resolve().parents[2]
FITTER_SHA256 = "67f31d5fafa3a77689894c93deade10ab22a34252254fd1d07c686a621c3f2fa"
COLUMNS = ("width", "start", "step", "arm", "loss")


def fit_means(lines):
    reader = csv.DictReader(lines)
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError("expected CSV columns width,start,step,arm,loss in that order")
    expected = {(width, start) for width in FIT_WIDTHS for start in range(STARTS)}
    scores = {}
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("malformed fit CSV row")
        cell = int(row["width"]), int(row["start"])
        if cell not in expected or cell in scores:
            raise ValueError(f"unexpected or duplicate fitting start: {cell}")
        if int(row["step"]) != FINAL_STEP or row["arm"] != "fresh":
            raise ValueError("only the terminal fresh branch can enter the fit")
        loss = float(row["loss"])
        if not math.isfinite(loss) or loss <= 0:
            raise ValueError(f"invalid fitting loss: {cell}")
        scores[cell] = loss
    if scores.keys() != expected:
        raise ValueError(f"missing fitting starts: {sorted(expected - scores.keys())}")
    return [math.fsum(scores[width, start] for start in range(STARTS)) / STARTS
            for width in FIT_WIDTHS]


def forecast(fit_bytes):
    means = fit_means(fit_bytes.decode("utf-8").splitlines())
    fitter = ROOT / "py_src/two_term_lrt.py"
    if hashlib.sha256(fitter.read_bytes()).hexdigest() != FITTER_SHA256:
        raise ValueError("one-term fitter differs from the registered source")
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from py_src.two_term_lrt import N_REF, fit_batch

    result = dict(step=FINAL_STEP, arm="fresh", fitting_widths=FIT_WIDTHS,
                  target_widths=TARGET_WIDTHS, fit_csv_sha256=hashlib.sha256(fit_bytes).hexdigest(),
                  fitter_sha256=FITTER_SHA256, fit_means=means, forecasts={})
    cut = len(FIT_WIDTHS)
    for count in ("body", "full"):
        n = np.array([getattr(width, count) for width in WIDTHS]) / N_REF
        one, _ = fit_batch(n[:cut], np.array([means]))
        params = {key: float(one[key][0]) for key in ("E", "a", "alpha", "rss")}
        pred = params["E"] + params["a"] * n[cut:]**(-params["alpha"])
        if all(math.isfinite(x) for x in (*params.values(), *pred)):
            result["forecasts"][count] = dict(parameters=params, predictions=pred.tolist())
        else:
            result["forecasts"][count] = dict(status="unresolved", reason="undefined fit or forecast")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_csv", type=Path)
    parser.add_argument("prediction_receipt", type=Path)
    args = parser.parse_args()
    receipt = json.dumps(forecast(args.fit_csv.read_bytes()), allow_nan=False, indent=2) + "\n"
    with args.prediction_receipt.open("x") as stream:
        stream.write(receipt)


if __name__ == "__main__":
    main()
