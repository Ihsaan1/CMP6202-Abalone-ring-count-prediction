"""Check stored results without training a model or downloading data.

Checks cover the data split, model selection and reported test results.
The checks use direct arithmetic instead of scikit-learn's metric functions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import EXTERNAL, PANELS, mask_invalid, read_data

FOLDER = Path(__file__).resolve().parent / "results"


def verify():
    raw = read_data()
    split = pd.read_csv(FOLDER / "split.csv", index_col="source_line")
    assert raw.index.equals(split.index) and split.index.is_unique
    assert not raw.duplicated().any() and not raw.isna().any().any()
    assert split["group"].nunique() == raw[EXTERNAL].drop_duplicates().shape[0] == 4175
    assert split.groupby("group")["fold"].nunique().max() == 1
    assert raw.join(split).groupby(EXTERNAL)["fold"].nunique().max() == 1
    assert (split["set"].eq("test") == split.fold.eq(0)).all()
    assert set(split.fold) == set(range(6))
    tr = raw[split["set"] == "train"]
    te = raw[split["set"] == "test"]
    assert (len(tr), len(te)) == (3341, 836)
    # The laboratory features must never change the field measurements.
    assert "Rings" not in set().union(*PANELS.values())
    assert mask_invalid(raw[EXTERNAL]).equals(mask_invalid(raw[PANELS["Full"]])[EXTERNAL])
    flags = pd.read_csv(FOLDER / "flagged_cells.csv")
    assert len(flags) == 10 and flags.source_line.nunique() == 8
    for row in flags.itertuples():
        assert raw.at[row.source_line, row.column] == row.original
        assert np.isnan(mask_invalid(raw).at[row.source_line, row.column])
    freq = pd.read_csv(FOLDER / "training_rings.csv", index_col=0)["count"]
    for n in range(1, 30):
        assert freq.get(n, 0) == int(np.count_nonzero(tr.Rings.to_numpy() == n))
    assert (tr.Rings.ge(15).sum(), tr.Length.eq(.625).sum()) == (289, 79)
    print("PASS  Source hash, row assignments, groups, field isolation, flags and chart counts")
    summary = pd.read_csv(FOLDER / "metrics.csv", index_col="model")
    grid = pd.read_csv(FOLDER / "grid_search.csv")
    assert len(grid) == 90 and len(summary) == 10
    scores = grid[[f"fold_{k}" for k in range(1, 6)]].to_numpy()
    np.testing.assert_allclose(grid.cv_mae, scores.mean(axis=1))
    np.testing.assert_allclose(grid.cv_sd, scores.std(axis=1))
    for key, frame in grid.groupby("model"):
        best = frame.loc[frame.cv_mae.idxmin()]
        np.testing.assert_allclose(summary.at[key, "cv_mae"], best.cv_mae)
        assert best.parameters == summary.at[key, "parameters"]
    winners = json.loads((FOLDER / "selected_models.json").read_text())
    for panel, key in winners.items():
        assert key == summary.loc[summary.index.str.startswith(panel + "_"), "cv_mae"].idxmin()
    print("PASS  All 450 validation scores and the selection of each model")
    for label, subset in [("train", tr), ("test", te)]:
        p = pd.read_csv(FOLDER / f"{label}_predictions.csv", index_col="source_line")
        pd.testing.assert_series_equal(p.Rings, subset.Rings)
        assert p.Median.eq(tr.Rings.median()).all()
        actual = p.Rings.to_numpy()
        for key in summary.index:
            diff = p[key].to_numpy() - actual
            calc = [np.abs(diff).mean(), np.sqrt(np.mean(diff**2)),
                    1 - np.sum(diff**2) / np.sum((actual - actual.mean())**2),
                    np.mean(diff), np.mean(np.abs(diff) <= 2)]
            fields = [label + "_" + item for item in ("mae", "rmse", "r2", "bias", "within_2")]
            np.testing.assert_allclose(calc, summary.loc[key, fields].astype(float), atol=1e-10)
    print("PASS  MAE, RMSE, R-squared, bias and two-ring coverage for train and test")
    intervals = pd.read_csv(FOLDER / "intervals.csv")
    for left, right, difference, low, high in intervals.itertuples(index=False, name=None):
        assert low < high
        np.testing.assert_allclose(difference, summary.at[left, "test_mae"] -
                                   summary.at[right, "test_mae"], atol=1e-10)
    bands = pd.read_csv(FOLDER / "bands.csv")
    for row in bands.itertuples():
        indices = {"1-7": p.Rings <= 7, "8-14": p.Rings.between(8, 14), "15+": p.Rings >= 15}
        errors = (p[row.model] - p.Rings)[indices[row.band]]
        assert row.n == len(errors) and row.underestimates == (errors < 0).sum()
        np.testing.assert_allclose([row.mae, row.bias], [errors.abs().mean(), errors.mean()])
    for row in pd.read_csv(FOLDER / "review_budgets.csv").itertuples():
        ix = np.argsort(-p[row.model].to_numpy(), kind="stable")[:row.checked]
        assert int((p.Rings.iloc[ix] >= 15).sum()) == row.found
        assert row.found + row.missed == p.Rings.ge(15).sum()
    print("PASS  Paired differences, error bands and all review budgets")


if __name__ == "__main__":
    verify()
