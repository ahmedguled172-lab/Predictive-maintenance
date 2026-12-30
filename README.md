# Predictive Maintenance: Remaining Useful Life of Turbofan Engines

This project estimates how many operating cycles a jet engine has left before it fails. It uses NASA's C-MAPSS turbofan degradation data (the FD001 subset), builds rolling window features from the sensor readings, and compares a linear regression with a random forest. I also look at which sensors the models rely on most.

Everything is written in Python with pandas and scikit-learn, and every number below comes from running the code in this repo.

## Results

Models are scored two ways:

- **Cross-validation (CV):** 5 folds on the 100 training engines, split by engine so no engine appears in both the training and validation side. The score is RMSE on all rows of the held-out engines, against the capped RUL target.
- **Test:** train on all 100 training engines, then predict the last observed cycle of each of the 100 official test engines. The score is against NASA's true RUL values, which are not capped.

The two columns use different targets, so compare models within a column, not across columns.

| Features | Model | CV RMSE (mean +/- std) | Test RMSE | Test MAE |
|---|---|---|---|---|
| none | Mean baseline | 41.67 +/- 0.00 | 43.07 | 35.90 |
| Raw sensors | Linear regression | 21.66 +/- 1.54 | 21.90 | 17.61 |
| Raw sensors | Random forest | 18.58 +/- 0.71 | 17.99 | 13.16 |
| Rolling window | Linear regression | 20.24 +/- 1.09 | 18.67 | 15.15 |
| Rolling window | Random forest | **13.46 +/- 0.57** | **14.33** | **11.37** |

RMSE and MAE are in operating cycles. The full table is in `results/model_comparison.csv` and the per-fold scores are in `results/cv_fold_results.csv`.

What stands out:

- The random forest beats linear regression with both feature sets, and rolling window features help both models. The biggest gain is for the random forest, where test RMSE drops from 17.99 to 14.33.
- All models are far better than predicting the average (43.07), so the sensors clearly carry a degradation signal.
- The forest tends to predict more remaining life than an engine really has in the middle range. For engines with a true RUL between 30 and 100 cycles it over-predicted for roughly 8 in 10 of them, by about 8 to 12 cycles on average. In maintenance that is the costly direction, since it means servicing too late.
- Predictions can't go much above the 125 cycle cap used in training (the highest was 124.2), so engines with a true RUL above 125 are underestimated by construction.

![Predicted vs true RUL on the test engines](results/figures/test_predictions.png)

## Which sensors mattered

I used two measures and they do not fully agree, which is worth knowing before reading anything into either one.

![Sensor importance](results/figures/sensor_importance.png)

- **Permutation importance** (left): I trained a forest on 80 engines, then on the 20 held-out engines I shuffled all four features of one sensor together (raw value, rolling mean, rolling std, rolling slope) and measured how much RMSE got worse. The baseline RMSE on those 20 engines was 12.12. Shuffling core speed (Nc) hurt the most, adding 3.83 cycles of error.
- **Impurity importance** (right): the forest's built-in measure, summed over each sensor's four features, from the model trained on all 100 engines.

Six sensors show up in the top eight of both rankings: Nc, Ps30, T24, T30, T50 and htBleed. The order differs because many of these sensors move together as the engine degrades, so the forest can split credit between them in different ways. Permuting one sensor while its correlated neighbors stay intact also understates how much that group of signals matters. I would read the result as "this group of temperature, pressure and core speed sensors carries the signal", not as a strict ranking. The error bars in the left plot only reflect the randomness of the shuffles (5 repeats), not the choice of which 20 engines were held out.

The trend plot shows the top four sensors by permutation importance, lined up so that failure is at the right edge.

![Sensor trends before failure](results/figures/sensor_trends.png)

Ps30 and T30 climb steadily over roughly the last 100 cycles in almost every engine. Nc and NRc rise sharply in many engines, but some engines stay flat or drift down, so the average line hides a lot of engine to engine variation. FD001's only fault mode is high pressure compressor degradation, and several of the top sensors (T30, Ps30, Nc, NRc, phi) measure conditions at or near the compressor outlet and the engine core, which fits that picture. I did not test this beyond the importance scores, so it is a plausible reading and not a proven one.

## What the code does

1. **Load FD001.** 100 training engines run to failure (20,631 rows), 100 test engines that stop before failure (13,096 rows), and the true RUL at the last cycle of each test engine.
2. **Label RUL.** For training engines, RUL is the number of cycles left until the engine's last recorded cycle. The training target is capped at 125, a common convention, because early in an engine's life there is no visible degradation to learn from.
3. **Drop uninformative columns.** Sensors with fewer than 3 distinct values are removed. That removes 7 of the 21 sensors (1, 5, 6, 10, 16, 18, 19). The three operational settings are also dropped since FD001 has a single operating condition.
4. **Build rolling window features.** For each of the 14 remaining sensors, within each engine, over the trailing 30 cycles: mean, standard deviation and slope, plus the raw reading. That gives 56 features per row. Windows only look backward and never cross from one engine into another. The unit tests check both.
5. **Evaluate.** Grouped cross-validation and the official test set, as described above.
6. **Explain.** Grouped permutation importance and impurity importance, plus the trend plots.

Choices I made up front and did not tune: window of 30 cycles, RUL cap of 125, 100 trees, minimum 5 samples per leaf, a third of the features per split. The test set was only used for the final scores.

## Limitations

- This is one subset (FD001) with one operating condition and one fault mode. The same code would not work as is on FD002 or FD004, which mix six operating conditions and need the sensors normalized per condition first.
- There are only 100 engines in training and 100 in test, so the scores have noticeable uncertainty. The fold to fold standard deviation in CV is about 0.6 cycles for the best model, and the test RMSE of 14.33 should be read with that in mind.
- No hyperparameter search, and no comparison against sequence models such as LSTMs or 1D CNNs, which are commonly used on this dataset.
- Importance scores describe what the model uses, not what physically causes failure.

## Run it

Developed on Python 3.12 with pandas 3 and scikit-learn 1.9. I also ran everything on pandas 2.2 and scikit-learn 1.5. The test scores came out identical, and the CV means moved by at most about 0.3 cycles, because scikit-learn assigns engines to folds slightly differently between versions.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python run_pipeline.py
pytest
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The full pipeline took about two minutes on a single CPU core. The forest uses all available cores, so it should be faster on most laptops. Options:

```bash
python run_pipeline.py --window 10 --rul-cap 125 --folds 5 --seed 42 --output-dir results_window10
```

Outputs go to `results/`: `model_comparison.csv`, `cv_fold_results.csv`, `test_predictions.csv`, `sensor_importance.csv`, `metrics.json` and the three figures.

## Project layout

```
turbofan_rul/
  data.py          loading, RUL labels, sensor filtering, sensor names
  features.py      rolling mean, std and slope per engine
  modeling.py      baseline, linear regression, random forest
  evaluation.py    grouped CV, permutation and impurity importance
  plotting.py      the three figures
scripts/download_data.py   downloads FD001 and checks the row counts
run_pipeline.py            runs everything end to end
tests/                     unit tests for labels, filtering and features
results/                   metrics, tables and figures from the run above
```

## Data

NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set, created by the NASA Ames Prognostics Center of Excellence. The download script pulls the three FD001 files from a public GitHub mirror (`edwardzjl/CMAPSSData`) and checks that the row counts match FD001 (20,631, 13,096 and 100). The data files are not committed to this repo.

A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," International Conference on Prognostics and Health Management (PHM08), 2008.

Sensor names and descriptions in `turbofan_rul/data.py` come from the standard C-MAPSS sensor table.
