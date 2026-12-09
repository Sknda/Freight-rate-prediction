# Freight Rate Prediction

Predicts the posted rate of a freight load. The model is trained on January-October 2025 loads and used to predict the November-December 2025 loads in `data/validation.csv`, plus a fixed December load (Lexington to Fort Wayne) for the December chart.

## Results

Rolling time-based validation (train on the past, test on the next two months), average of 3 folds:

| Model | MAE (all rows) | MAE (clean rows) | MAPE (all rows) | MAPE (clean rows) |
|---|---|---|---|---|
| Baseline (median rate per mile by equipment x distance) | $229.01 | $178.02 | 10.29% | 8.07% |
| LightGBM (final model) | **$105.85** | **$53.03** | **4.56%** | **2.25%** |

"Clean rows" are test loads with a rate per mile between $1.20 and $4.00. "All rows" includes the extreme rates, which no model can predict. Per-fold numbers are in `outputs/cv_results.csv` after a run.

## Setup

Tested on Python 3.15.0 (Windows). Any recent Python 3 with prebuilt wheels for the packages below should also work.

```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

From the repository root:

```bash
python src/train_predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The first command runs the rolling validation, trains the final model, and writes:

- `validation_predictions.csv` : `load_id,predicted_rate` for all 12,000 validation loads
- `data/december_chart_inputs.csv` : the `predicted_rate` column filled in (this is the file `score.py` reads)
- `outputs/cv_results.csv` : validation metrics per fold

The second command validates both files and creates `scorer_results/candidate_december.png`. Use `python src/train_predict.py --skip-cv` to skip the validation step. The run takes about a minute on a laptop.

## Repository layout

```
data/                     input CSVs (train_test, validation, templates)
src/train_predict.py      validation, training and prediction
score.py                  provided scorer
requirements.txt
validation_predictions.csv        (generated)
outputs/cv_results.csv            (generated)
scorer_results/candidate_december.png   (generated)
```

## Approach

### Validation and data split
The validation file covers November-December, after every training load, so the task is a forecast of the next two months. A random split would let the model see loads from the same days it is tested on, which gives overly optimistic scores. Instead:

| Fold | Train | Test |
|---|---|---|
| 1 | Jan - Jun | Jul - Aug |
| 2 | Jan - Jul | Aug - Sep |
| 3 | Jan - Aug | Sep - Oct |

Anything learned from data (medians used to fill gaps, the recency weights) is computed from the training part of each fold only.

### Data-quality issues and how they were handled
- **`quote_signal` is unreliable and is not used.** Its correlation with rate per mile is about +0.96 in Jan, Feb, Mar, Jun and Sep, about -0.96 in Apr, May, Jul and Oct, and about 0 in Aug. A real pricing signal does not reverse direction month to month. A random split would hide this because every month appears in both halves.
- **Negative weights** (292 train, 145 validation rows, all exactly mirrored values such as -47,500): treated as sign errors and replaced by their absolute value.
- **Missing values:** `weight` (300 train, 165 validation) is filled with the training median. `market_index` (374 train, 249 validation) is filled with that day's median, since about 98% of its variance is between days rather than between loads.
- **Extreme rates:** 340 training loads have a rate per mile above $4 and 335 below $1.20 (the median is about $2.15). These rows are dropped from training only. Evaluation keeps them and reports error both with and without them, because the real validation set probably contains similar rows.
- **Cities not seen in training:** 8 cities (for example Chicago, Charlotte, San Diego) appear only in the validation data. The model uses coordinates and distance rather than city names, so it can still predict for them.

### Model
- **Target:** rate per mile, multiplied by distance to get the predicted rate. The raw rate mostly scales with distance, so rate per mile is easier to learn.
- **Features:** distance, weight, market index, equipment, pickup and delivery coordinates.
- **Not used:** `quote_signal` (see above), and any month or date feature. A tree model cannot extrapolate to months it has not seen. A day-of-week feature was tried and removed because it made validation error worse.
- **Algorithm:** LightGBM with a Huber loss, which limits the influence of extreme rates.
- **Recency weighting:** training loads are weighted by age with a 14-day half-life. Pricing drifts over time, and recent loads predict the near future better. Validation error fell by about 15% compared with no weighting. Half-lives of 7, 14, 21, 30 and 45 days were compared and 14 had the lowest error.

### December chart
The December input file has no coordinates or market index. Coordinates come from a city lookup built from the data (each city has exactly one coordinate pair), and `market_index` is each day's median over the December rows of `validation.csv`. Only the date changes, as the scorer requires.

In `validation.csv`, `market_index` has a strong weekly cycle (peaking mid-week and dipping over the weekend and Monday):

| Day | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|---|
| Average `market_index` | 0.846 | 0.921 | 1.002 | 1.027 | 0.980 | 0.895 | 0.835 |

Because the model has no date or day-of-week feature, the weekly shape of the December chart comes entirely from `market_index`. Even though `market_index` swings from about 0.83 to 1.03, the predicted rate on the December chart moves by only about 2% ($823 to $842). Median rate per mile in the training data varies by only about 2% across weekdays ($2.13 on Sunday/Monday to $2.17 on Thursday), so the model learned a weak sensitivity to `market_index` and translates its large weekly swing into a ~2% rate swing.

## Limitations
- There is no earlier December in the data, so the model cannot learn holiday-season effects. The December chart reflects the market index only, and is not a holiday forecast.
- Some distances are much longer than the straight-line distance between the coordinates (111 training and 34 validation rows exceed 1.6 times the straight-line distance). They were not corrected or removed.
- Hyperparameters other than the recency half-life were not tuned, to keep the solution simple and within the time limit.
- Only three validation folds are available, so small differences between settings (under about 3%) should not be over-interpreted.