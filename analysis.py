"""Estimate abalone ring counts using measurements available at different stages.

Run 'python analysis.py' from any working directory. No downloads are needed.
Source: Nash et al. (1994), https://doi.org/10.24432/C55C7W, CC BY 4.0.
Tables and figures are saved in the results and figures folders.
See README.md for the study design and reproduction instructions.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from figures import draw_all

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "abalone.data"
SHA256 = "de37cdcdcaaa50c309d514f248f7c2302a5f1f88c168905eba23fe2fbc78449f"
EXTERNAL = ["Length", "Diameter", "Height", "Whole_weight"]
PARTS = ["Shucked_weight", "Viscera_weight", "Shell_weight"]
COLUMNS = ["Sex", *EXTERNAL, *PARTS, "Rings"]
PANELS = {
    "External": EXTERNAL,
    "PlusSex": EXTERNAL + ["Sex"],
    "Full": EXTERNAL + ["Sex"] + PARTS,
}
SEED = 42
TARGET = "Rings"
FAMILIES = ("Ridge", "Spline", "Forest")


def read_data():
    """Check the bytes before parsing. Source line 1 is an observation, not a header."""
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA256:
        raise ValueError("The raw data differ from UCI's original file. See data/SOURCE.md.")
    data = pd.read_csv(RAW, header=None, names=COLUMNS)
    data.index = pd.RangeIndex(1, len(data) + 1, name="source_line")
    assert data.shape == (4177, 9) and data[TARGET].notna().all()
    assert set(data.Sex.unique()) == {"F", "M", "I"}
    assert (data[TARGET] > 0).all()
    return data


def split_data(data):
    """Use exactly the same folds for every panel. No labels enter the group key."""
    groups = data.groupby(EXTERNAL, sort=True, dropna=False).ngroup()
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train, test = next(split.split(data, groups=groups))
    g_train = groups.iloc[train]
    assert set(g_train).isdisjoint(groups.iloc[test])
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(data.iloc[train], groups=g_train))
    membership = pd.DataFrame({"group": groups, "set": "test", "fold": 0})
    for i, (fit, val) in enumerate(folds, start=1):
        assert set(g_train.iloc[fit]).isdisjoint(g_train.iloc[val])
        membership.loc[data.index[train[val]], ["set", "fold"]] = ["train", i]
    assert membership["set"].eq("train").sum() == len(train)
    return data.iloc[train].copy(), data.iloc[test].copy(), folds, membership


def mask_invalid(x):
    """Apply row-wise plausibility checks. Never read Rings or use learned cut-offs.

    Comparisons involving a component only flag the component itself. This keeps
    the external columns independent of any measurements taken later in the lab.
    """
    clean = x.copy()
    clean.loc[(x.Height <= 0) | (x.Height > x.Diameter), "Height"] = np.nan
    # Length is defined as the longest measurement. The erroneous cell is unknown.
    clean.loc[x.Diameter > x.Length, ["Length", "Diameter"]] = np.nan
    for part in PARTS:
        if part in x:
            clean.loc[x[part] > x.Whole_weight, part] = np.nan
    return clean


def describe_training(train, folder):
    """Save original-scale summaries before masking. Verify chart inputs separately."""
    train.describe().T.to_csv(folder / "training_summary.csv")
    train.corr(numeric_only=True).to_csv(folder / "training_correlations.csv")
    train.groupby("Sex").Rings.describe().to_csv(folder / "training_sex.csv")
    freq = train.Rings.value_counts().sort_index().rename("count")
    freq.to_csv(folder / "training_rings.csv")
    length_stats = train.groupby("Length").Rings.agg(["size", "min", "median", "max"])
    length_stats.to_csv(folder / "training_lengths.csv")
    by_value = np.bincount(train.Rings.to_numpy())
    np.testing.assert_array_equal(by_value[freq.index], freq.to_numpy())
    assert freq.sum() == len(train)
    np.testing.assert_allclose(np.corrcoef(train.Length, train.Diameter)[0, 1],
                               train.Length.corr(train.Diameter))
    assert length_stats["size"].sum() == len(train)


def make_candidate(family, columns):
    """Put all fitted transformations inside the CV pipeline, including imputation."""
    numeric = [column for column in columns if column != "Sex"]
    steps = [("median", SimpleImputer(strategy="median"))]
    if family == "Spline":
        # Cubic basis functions allow a curve for each measurement individually.
        steps.append(("curve", SplineTransformer(degree=3, knots="quantile",
                                                 include_bias=False)))
    if family != "Forest":
        steps.append(("scale", StandardScaler()))
    transforms = [("num", Pipeline(steps), numeric)]
    if "Sex" in columns:
        transforms.append(("sex", OneHotEncoder(handle_unknown="ignore",
                                                sparse_output=False), ["Sex"]))
    prep = ColumnTransformer(transforms, remainder="drop")
    if family == "Forest":
        model = RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1)
        grid = {"model__min_samples_leaf": [1, 5, 15], "model__max_features": [0.5, 1.0],
                "model__max_depth": [8, None]}
    elif family == "Spline":
        model = Ridge()
        grid = {"prep__num__curve__n_knots": [3, 5, 7],
                "model__alpha": [0.1, 1.0, 10.0, 100.0]}
    elif family == "Ridge":
        model = Ridge()
        grid = {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
    else:
        raise ValueError(f"Unknown family: {family}")
    return Pipeline([("prep", prep), ("model", model)]), grid


def tune_model(pipe, grid, folds, x_train, y_train, jobs):
    """Select by the smallest mean fold MAE. Scikit-learn maximises negative MAE."""
    search = GridSearchCV(pipe, grid, cv=folds, n_jobs=jobs,
                          scoring="neg_mean_absolute_error",
                          refit=True, error_score="raise")
    search.fit(x_train, y_train)
    return search


def fit_models(train, folds, folder, jobs):
    """Perform all tuning without passing in the test set."""
    y = train[TARGET]
    records, models, winners = [], {}, {}
    models["Median"] = (DummyRegressor(strategy="median").fit(train[EXTERNAL], y), EXTERNAL)
    baseline = [np.abs(y.iloc[val] - y.iloc[fit].median()).mean() for fit, val in folds]
    rows = [{"model": "Median", "cv_mae": np.mean(baseline), "cv_sd": np.std(baseline),
             "parameters": "training median"}]
    for panel, columns in PANELS.items():
        panel_scores = {}
        x_train = mask_invalid(train[columns])
        for family in FAMILIES:
            key = f"{panel}_{family}"
            pipe, grid = make_candidate(family, columns)
            search = tune_model(pipe, grid, folds, x_train, y, jobs)
            result = search.cv_results_
            models[key] = search.best_estimator_, columns
            panel_scores[key] = -search.best_score_
            print(f"{key:20}  CV MAE {-search.best_score_:.4f}", flush=True)
            for j, params in enumerate(result["params"]):
                record = {"model": key, "cv_mae": -result["mean_test_score"][j],
                          "cv_sd": result["std_test_score"][j],
                          "parameters": json.dumps(params, sort_keys=True)}
                records.append({**record, "rank": result["rank_test_score"][j],
                                **{f"fold_{k+1}": -result[f"split{k}_test_score"][j]
                                   for k in range(len(folds))}})
                if j == search.best_index_:
                    rows.append(record)
        winners[panel] = min(panel_scores, key=panel_scores.get)
    pd.DataFrame(records).to_csv(folder / "grid_search.csv", index=False)
    (folder / "selected_models.json").write_text(json.dumps(winners, indent=2) + "\n")
    return models, pd.DataFrame(rows).set_index("model"), winners


def scores(y, pred):
    """Keep continuous predictions. A positive bias means overprediction."""
    error = np.asarray(pred) - np.asarray(y)
    return {"mae": mean_absolute_error(y, pred), "rmse": root_mean_squared_error(y, pred),
            "r2": r2_score(y, pred), "bias": error.mean(),
            "within_2": (np.abs(error) <= 2).mean()}


def evaluate(models, frame, folder, label):
    """Save predictions so the reported metrics can be checked without refitting."""
    predictions = frame[[TARGET]].copy()
    metrics = {}
    for key, (model, columns) in models.items():
        x = mask_invalid(frame[columns])
        predictions[key] = model.predict(x)
        metrics[key] = scores(frame[TARGET], predictions[key])
    predictions.to_csv(folder / f"{label}_predictions.csv")
    return pd.DataFrame(metrics).T.add_prefix(label + "_"), predictions


def paired_intervals(pred, winners, groups, repetitions=5000):
    """Bootstrap paired differences by external profile, retaining whole groups.

    A positive result means the second method reduces MAE. These intervals
    condition on the fitted models and do not repeat model selection.
    """
    a, b, c = (winners[k] for k in PANELS)
    pairs = [("Median", a), ("External_Ridge", "External_Spline"),
             ("External_Spline", "External_Forest"), (a, b), (b, c), (a, c)]
    losses = pred.drop(columns=TARGET).sub(pred.Rings, axis=0).abs()
    group_errors = losses.groupby(groups).sum()
    size = groups.value_counts().reindex(group_errors.index).to_numpy()
    diff = np.column_stack([group_errors[l] - group_errors[r] for l, r in pairs])
    rng = np.random.default_rng(SEED)
    samples = []
    for start in range(0, repetitions, 100):
        indices = rng.integers(len(size), size=(min(100, repetitions - start), len(size)))
        samples.append(diff[indices].sum(axis=1) / size[indices].sum(axis=1)[:, None])
    lower, upper = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    return pd.DataFrame({"from": [l for l, r in pairs], "to": [r for l, r in pairs],
                         "mae_reduction": diff.sum(axis=0) / size.sum(),
                         "lower_95": lower, "upper_95": upper})


def subgroup_errors(pred, winners):
    """Observed-count bands are diagnostics, never inputs to prediction."""
    bands = pd.cut(pred.Rings, [-np.inf, 7, 14, np.inf], labels=["1-7", "8-14", "15+"])
    rows = []
    for name, part in pred.groupby(bands, observed=True):
        for key in winners.values():
            rows.append({"band": name, "model": key, "n": len(part),
                         **scores(part.Rings, part[key]),
                         "underestimates": int((part[key] < part.Rings).sum())})
    return pd.DataFrame(rows)


def review_budgets(pred):
    """Explore rankings at three hypothetical budgets, after model selection.

    The positive group here is only a reporting convention. This diagnostic
    never changes the fitted regressors or chooses a new winner.
    """
    total = int(pred.Rings.ge(15).sum())
    rows = []
    for key in pred.columns.drop([TARGET, "Median"]):
        ranked = pred.sort_values(key, ascending=False, kind="stable")
        for fraction in (0.05, 0.10, 0.20):
            budget = int(np.ceil(fraction * len(pred)))
            found = int(ranked.Rings.iloc[:budget].ge(15).sum())
            rows.append({"model": key, "budget_fraction": fraction, "checked": budget,
                         "found": found, "missed": total - found, "recall": found / total,
                         "precision": found / budget, "random_expected": budget * total / len(pred)})
    return pd.DataFrame(rows)


def shuffle_importance(model, test, repetitions=30):
    """Shuffle related columns jointly while preserving their internal pairing.

    Apply the row checks first. Otherwise shuffling one column might trigger
    extra masking, confounding reliance on the feature with a cleaning rule.
    """
    x = mask_invalid(test[EXTERNAL])
    base = mean_absolute_error(test.Rings, model.predict(x))
    rng = np.random.default_rng(SEED)
    blocks = {"Length and diameter": EXTERNAL[:2], "Height": ["Height"],
              "Whole weight": ["Whole_weight"], "All four together": EXTERNAL}
    rows = []
    for name, columns in blocks.items():
        deltas = []
        for _ in range(repetitions):
            shuffled = x.copy()
            shuffled[columns] = x[columns].to_numpy()[rng.permutation(len(x))]
            deltas.append(mean_absolute_error(test.Rings, model.predict(shuffled)) - base)
        rows.append({"block": name, "mean_mae_increase": np.mean(deltas),
                     "shuffle_sd": np.std(deltas, ddof=1)})
    return pd.DataFrame(rows)


def run(jobs=1):
    """Regenerate the tables and plots in a deterministic order."""
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    data = read_data()
    train, test, folds, membership = split_data(data)
    membership.to_csv(folder / "split.csv")
    describe_training(train, folder)
    with threadpool_limits(limits=1):
        models, summary, winners = fit_models(train, folds, folder, jobs)
        training, _ = evaluate(models, train, folder, "train")
        testing, pred = evaluate(models, test, folder, "test")
        results = summary.join(training).join(testing)
        results.to_csv(folder / "metrics.csv")
        pred_groups = membership.loc[pred.index, "group"]
        paired_intervals(pred, winners, pred_groups).to_csv(folder / "intervals.csv", index=False)
        budgets = review_budgets(pred)
        budgets.to_csv(folder / "review_budgets.csv", index=False)
        bands = subgroup_errors(pred, winners)
        bands.to_csv(folder / "bands.csv", index=False)
        importance = shuffle_importance(models[winners["External"]][0], test)
        importance.to_csv(folder / "importance.csv", index=False)
    # Save a cell-level audit without modifying the published source data.
    flags = mask_invalid(data.drop(columns=TARGET)).isna()
    flagged = flags.stack().loc[lambda s: s].reset_index()
    flagged.columns = ["source_line", "column", "flagged"]
    flagged["original"] = [data.loc[i, c] for i, c in zip(flagged.source_line, flagged.column)]
    flagged["set"] = flagged.source_line.map(membership["set"])
    flagged.to_csv(folder / "flagged_cells.csv", index=False)
    print("Missing cells, exact duplicate rows:", data.isna().sum().sum(), data.duplicated().sum())
    print("Training, test, external profiles:", len(train), len(test), membership.group.nunique())
    print(results[["train_mae", "cv_mae", "test_mae", "test_rmse", "test_r2"]].round(4))
    draw_all(train, results, pred, winners, budgets, ROOT / "figures")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel CV workers, e.g. 2")
    run(parser.parse_args().jobs)
