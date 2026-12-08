# Estimating abalone ring counts from external measurements

Can a fisheries team estimate a shell's ring count from its length, diameter, height and whole weight? This project compares those measurements with two richer sets of inputs from the UCI Abalone data.

The external random forest achieved a test mean absolute error of 1.769 rings. It underestimated 74 of the 75 shells with at least 15 observed rings. The results support testing a ranking for manual review. They do not establish that the model can replace manual counts.

## Reproduce the report

Extract the entire project first. Use Python 3.12 and run the following from the directory containing this README. Initial package installation requires internet access. The study runs offline once the dependencies are installed.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analysis.py --jobs 2
.\.venv\Scripts\python.exe verify_results.py
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis.py --jobs 2
.venv/bin/python verify_results.py
```

Use one worker by omitting `--jobs 2` on a lower-memory computer. The scripts use paths relative to their own files. A run replaces the derived tables and images in `results/` and `figures/`. The source files stay unchanged. The verification script can also check the supplied results directly. Four PASS messages indicate that all assertions ran successfully. Do not run Python in optimised mode because this disables assertions.

**Notebook option**

The executed [notebook](Abalone_Analysis.ipynb) displays the figures and principal tables. It imports the adjacent scripts. To run it, install JupyterLab and ipykernel in the same environment, e.g. `python -m pip install jupyterlab ipykernel` with the environment activated. Start `python -m jupyterlab`, open the notebook and run all cells in order. Use a Python 3.12 kernel with the pinned dependencies. Step 3 fits the full study, so a separate script run is optional.

## Study design

1. Check the [original source and licence](data/SOURCE.md). Load the headerless file and assign each observation its original one-based line number.
2. Group identical external profiles. GroupShuffleSplit reserves 836 rows for testing. The five validation folds keep matching profiles together across 3,341 training records. The split, folds, forests and resampling use seed 42.
3. Use a training median benchmark. Compare linear ridge, ridge on cubic spline features and a random forest on three input sets. The terms External, PlusSex and Full refer to four measurements, those four plus the recorded category, and all eight inputs. The 90 settings give 450 validation fits, followed by refitting each winning configuration. The scoring criterion is mean fold MAE.
4. Apply fixed plausibility rules to each row. Estimate medians, encodings, knots and scaling inside the fitting pipeline. Keep test data out of selection. Predict continuous counts without rounding.
5. Compare absolute error, RMSE, R², signed error and the share within two rings. Resample paired test profiles 5,000 times for percentile intervals. Shuffle blocks of external predictors 30 times. Examine budgets of 5%, 10% and 20% as a separate exploratory exercise. The high-count threshold of 15 is a diagnostic choice.

## Where to find the evidence

| File | Contents |
| --- | --- |
| [analysis.py](analysis.py) | Source integrity, groups, preprocessing, model search, intervals and ranking |
| [figures.py](figures.py) | Four charts drawn from the data and fitted predictions |
| [verify_results.py](verify_results.py) | Checks for data separation and independent arithmetic on the saved predictions |
| [split.csv](results/split.csv) | Source line, profile, partition and fold, with 0 for the held-out set |
| [flagged_cells.csv](results/flagged_cells.csv) | Original values masked by the quality rules |
| [grid_search.csv](results/grid_search.csv) | Hyperparameters, validation MAE for each fold, mean, standard deviation and rank within each search |
| [metrics.csv](results/metrics.csv) | Training, validation and test performance alongside selected settings |
| [selected_models.json](results/selected_models.json) | Winner for each input set, chosen by validation MAE |
| [test_predictions.csv](results/test_predictions.csv) | Observed rings and every model's test prediction |
| [bands.csv](results/bands.csv) | Error by observed count band. Bias equals predicted minus observed. |
| [intervals.csv](results/intervals.csv) | Positive reductions favour the second model. Intervals assume independent profiles, conditional on model fits. |
| [importance.csv](results/importance.csv) | Increase in MAE after shuffling. Correlations limit causal interpretation. |
| [review_budgets.csv](results/review_budgets.csv) | High counts found and missed under each manual review budget |

The results folder also includes the training predictions and the original training summaries. The main charts are in [figures](figures/). For a fair comparison on a new population, collect new site and date identifiers and freeze the model and screening rule before evaluation.

## Attribution

Nash, W., Sellers, T., Talbot, S., Cawthorn, A. and Ford, W. (1994) [Abalone](https://doi.org/10.24432/C55C7W). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project distributes the unmodified source and clearly separates derived outputs.

The scripts implement the analysis using scikit-learn, pandas, NumPy and Matplotlib. Method references include [grouped validation](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold), [leakage prevention](https://scikit-learn.org/stable/common_pitfalls.html), [spline features](https://scikit-learn.org/stable/auto_examples/linear_model/plot_polynomial_interpolation.html), [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) and [paired bootstrap resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
