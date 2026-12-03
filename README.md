# Used Car Price Prediction

Predicting the price of used Iranian cars (in million Tomans) from brand, age, mileage, engine volume, fuel, transmission and damage history.
The final model (gradient boosting on `log(Price)`) reaches a hold-out MAE of about 22 million Tomans (median error ≈ 5%), roughly 24.5% better than a linear baseline;
the dataset is probably synthetic, so this accuracy should be read as optimistic (see [Limitations](#7-limitations)).

## 1. Problem and data
The task is regression: predict `Price_Million_Tomans` for a used car. The dataset has 10,500 rows and 11 columns (12 brands: Pride, Peugeot 206, Samand, Pars, Tiba, Dena,
Sandro, Santa Fe, Tucson, Cerato, Sportage, Jack S5). Prices run from 50 to 3,461 million Tomans (median 233, mean 349), a strongly right-skewed distribution, so the model is
trained on `log(Price)` and every error is reported back in million Tomans via `exp()`.

A second file shipped with the dataset has no prices, so it cannot be used for evaluation. Instead, 25% of the training file (2,625 rows, stratified by brand) was held out and
left untouched until the final evaluation; the remaining 7,875 rows were used for all model selection with 5-fold cross-validation.
The main metric is MAE in million Tomans because it reads directly as "the average error".

## 2. Cleaning and features
- **Dropped:** `Car_ID` (identifier), `City` and `Color`. Neither city nor color carries signal: CV R² was 0.97680 without them and 0.97675 with them, and median price barely differs between colors (224 to 238).
- **`Car_Age = 1404 − Year`** replaces `Year` (keeping both would add a column with correlation exactly −1). Age is the second most important feature.
- **Missing values:** 382 missing `Distance_KM` values (3.6%, unrelated to price) are imputed with the training median. The string `None` in `Damage_History` is a real category (6,825 cars with no damage), so the file is read with `keep_default_na=False` to stop pandas from treating it as missing.
- **Encoding:** one-hot for `Brand`, `Transmission`, `Fuel_Type`, `Damage_History` (none are ordinal; merging "one piece" and "two pieces" made the model worse). Numeric columns are scaled.
- **No leakage:** the split happens first, and imputing, scaling and encoding live inside one scikit-learn `Pipeline`, so they are fitted on training folds only.

What the exploration showed: damage lowers price by about 9.5% (one piece), 17.4% (two pieces) and 44% (major accident) relative to undamaged cars; automatic cars cost about 25% more, and the gap
persists within brand and year; CNG cars are about 13% cheaper while diesel and gasoline are the same; price falls roughly 5.7 percentage points of the age-2 price per year, which is **linear in raw price**, not a constant percentage.
`Engine_Volume_CC` is effectively a brand label (each brand has exactly three values), so it carries almost no independent information.

## 3. Models and comparison
5-fold cross-validation on the training part (MAE in million Tomans):

| Model | CV MAE | Median % error | R² (log) |
|---|---|---|---|
| Dummy (training median) | 197.4 ± 5.1 | 40.7 | ≈ 0 |
| Linear Regression (baseline) | 29.2 ± 0.6 | 7.2 | 0.9766 |
| Decision Tree (depth 10) | 41.8 ± 1.2 | 8.9 | 0.9465 |
| Random Forest (200 trees) | 27.8 ± 1.5 | 6.0 | 0.9746 |
| Hist Gradient Boosting (defaults) | 22.7 ± 1.1 | 5.2 | 0.9840 |
| Same, 246 iterations (final) | 22.1 ± 0.7 | | |

Gradient boosting beat the linear baseline by about 22%. The advantage is not specific to damaged cars (the median % error drops for every damage level). Most of it comes from the age curve:
the linear model on `log(Price)` assumes a constant percentage drop per year, but the real drop is linear in raw price, so it bends in log space. Giving the linear model a free-form age curve closes more than half of the gap
(about 3.7 of the 6.6 million MAE); a single column `log(20 − Age)` does almost as well. Roughly 3 million MAE stays unexplained, with a weak hint of a damage × age interaction.
The random forest, by contrast, showed no clear advantage over the linear model. Adding `log(20 − Age)` to the boosting model changes nothing (22.64 both ways), as expected: trees only use the ordering of a feature, and a monotonic transform keeps it.

**Tuning was deliberately small.** The CV error keeps falling until about 220-250 iterations (learning rate 0.1) and rises afterwards (23.1 at 1,000 iterations), so the iteration count was set to 246 (a 2-3% gain; consistent across folds).
A coarse scan of `max_leaf_nodes` and `min_samples_leaf` found no reliable improvement: simpler trees raised the training error but not the validation error, which means the remaining error is mostly irreducible noise in the data, not model variance.
A full randomized search would have mostly added selection bias, so it was skipped.

## 4. Hold-out results (evaluated once)
| Model | Test MAE (million) | R² (log) |
|---|---|---|
| Linear Regression | 29.12 | 0.9783 |
| **Final model** | **21.97** | **0.9857** |

RMSE 43.53, median % error 5.04. The final model is about 24.5% better than the linear baseline.
Only these two models were scored on the hold-out, so the hold-out never drove model selection.

## 5. Error analysis
**MAE vs RMSE.** RMSE is about twice the MAE (43.5 vs 22.0) because a few large errors stretch the distribution: the top 5% of errors account for roughly 35% of the total absolute error.
Those are the expensive cars. Absolute error rises with price (correlation 0.62; MAE is about 8 million for Pride and over 100 million for Tucson and Sportage), but the *relative* error is nearly the same across brands
(median 4.6-6.6% for every brand with enough samples). This is what training on `log(Price)` does: it equalizes relative error, so absolute error grows automatically with price. It does not mean the model is worse on expensive cars.

**Where percentage error is higher.** By price quintile the median % error is 7.6% for the cheapest quintile and 4.1-5.5% for the rest. By age it rises from 3.5% (age ≤ 4) to 7.8% (age 12-14).
The cheapest quintile is mostly old and damaged cars with small prices, so a fixed absolute error is a larger fraction of the price. Plotting the signed % error against predicted price
(`analysis/residuals.png`) shows no overall bias (bin means between −1.2% and +0.4%), but a U-shaped spread: the standard deviation is about 12% in the two cheapest bins, 6-8% in the middle and 9.5% in the most expensive bin.
This matches having few samples at both extremes.

**Systematic bias.** The only group with a consistent bias is `Major_Accident`: the model over-predicts its price (hold-out bias −2.4%, median error 6.3% vs 4.9% without damage; among cars aged 11+, out-of-fold bias −3.4% vs −0.6%).
These are rare cars (475 of 10,500), and a rare category is pulled toward larger neighbouring groups. An earlier impression that the cheapest quintile is over-predicted turned out to be an artifact of grouping by *actual* price (regression to the mean); grouped by predicted price the bias is negligible.
The sharper limit is an artificial price floor: 103 rows have exactly the minimum price of 50, all are old Pride cars (see Limitations).

## 6. Feature importance
Permutation importance on the hold-out (drop in R² when one column is shuffled):

| Feature | R² drop |
|---|---|
| Engine_Volume_CC | 0.80 |
| Car_Age | 0.44 |
| Brand | 0.36 |
| Transmission | 0.058 |
| Damage_History | 0.057 |
| Distance_KM | 0.024 |
| Fuel_Type | 0.004 |

**Brand and engine volume cannot be ranked against each other.** Engine volume is effectively a brand label, so shuffling brand leaves the model able to reconstruct it from engine volume (small drop), while shuffling engine volume creates impossible combinations
such as a Pride with a Santa Fe engine (large drop). Shuffling both together with the same permutation gives a drop of 1.37. That is larger than the sum of the single drops (1.16) and even above 1, because permutation does not just remove information: it replaces it with *wrong* information,
and the model then predicts confidently for the wrong car, which is worse than guessing the mean.

**Age is the clear second.** This agrees with the exploration (adding age moved the linear model's R² from 0.75 to 0.97). **Damage has low overall importance despite a 44% price effect for major accidents**, because only 475 of 10,500 cars are major accidents:
a large effect on a small group becomes a small average effect. **Transmission, damage and mileage are minor; fuel type is irrelevant.** Mileage is weak in a simple correlation (−0.056) but still removes about a third of the remaining error once brand and age are in the model.
Permutation importance describes what the model relies on, not what causes the price.

## 7. Limitations
- **The data may be synthetic.** The dataset description does not say so, but six independent signs point that way: year and mileage are independent (r ≈ 0.007); fuel type is independent of brand with unrealistic combinations (diesel Pride, CNG Santa Fe);
  the brand mix is identical across cities; the three numeric features are pairwise independent; engine volume takes exactly three values per brand; mileage and year are uniformly distributed. R² of 0.986 and a ~5% median error are too good
  for a real used-car market, where condition, owners and negotiation matter. If the data is synthetic, the reported accuracy is optimistic and will not transfer to real prices; the only way to confirm is the original publisher.
- **Artificial price floor.** 103 rows (about 1%) have exactly the minimum price of 50, and all are old Pride cars (mean age 12.9; 45 major accidents). This looks like clipping of values that the generating process would have put below 50.
  The model cannot predict prices below 50 and would over-estimate such cars in the real market (`analysis/floor_check.py`).
- **Exploratory analysis used the whole file,** including the rows later held out (e.g. dropping city and color, keeping four damage levels, the age transform). These were coarse decisions, so the effect is small and optimistic, but the hold-out is not perfectly untouched.
- **Few samples at both price extremes** (expensive foreign brands, major accidents, Jack S5 with only 24 hold-out rows), which gives a larger error spread there.
- **Missing quality information:** no condition, number of owners or equipment, so there is an accuracy ceiling that no model on these columns can pass.

## 8. Corrections made along the way
- The number of missing `Damage_History` values was 6,825, not 2,110 (the string `None` is a category).
- The first feature ranking ("year medium, mileage weak") rested on simple correlation and was misleading: brand explains most of the variance and hides the other effects.
- "Constant ≈ 9% price drop per year" was only an average: the drop is linear in raw price, and the slopes are parallel across brands (no brand × age term needed).
- "Within a brand, a larger engine means a more expensive car" and "city is a proxy for brand mix" did not hold up in the data.
- The hint that effects are additive, so trees would help only a little, was too strong: boosting improved the error by about 22%.
- The claim that the cheapest quintile is systematically over-predicted came from grouping by actual price; by predicted price it is negligible.
- My expectation that CV is optimistic was wrong in direction: plain CV is slightly pessimistic (80% of the data per fold); the optimism comes from choosing the iteration count with the same CV.
- The hold-out MAE changed by about 1% with the library versions (21.73 in an environment with unrecorded versions, 21.97 with the pinned versions), so versions are pinned in `requirements.txt`.
- The separate test file has no prices, so it was useless for evaluation.

## 9. Run it
```
pip install -r requirements.txt
python train.py                               # train and evaluate
python analysis/error_analysis.py             # run from the project root
python analysis/permutation_importance.py
python analysis/floor_check.py
python analysis/iteration_curve.py
```
The dataset file iranian_used_cars_train.csv is included in the project root (see data/README.md). Tested with Python 3.15.2 and the exact versions in requirements.txt.