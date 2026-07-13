# Part 3: Advanced Machine Learning Models

## Project Overview

This is Part 3 of my medical insurance capstone project. In this part, I used more classification models to predict whether insurance charges are above the median. I kept the code simple so that I can understand each model and compare the results properly.

## Dataset

The project uses `cleaned_data.csv` from Part 1 and Part 2. It contains medical insurance information such as age, sex, BMI, children, smoker status, region, and charges. There are 1,337 rows after the duplicate row was removed.

The regression target from the earlier part is `charges`. For this Part 3 classification work, I used:

```python
y_clf = (charges > charges.median()).astype(int)
```

Here, 1 means charges are above the median and 0 means charges are at or below the median. I used the same preprocessing as Part 2: one-hot encoding for `sex`, `smoker`, and `region`; an 80/20 train-test split; `random_state=42`; and scaling fitted only on training data. This avoids data leakage.

## Project Files

```text
part3-capstone/
|-- cleaned_data.csv
|-- advanced_models.py
|-- part3.ipynb
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- best_model.pkl
|-- model_reload_validation.csv
|-- summary_model_comparison.csv
|-- decision_tree_results.csv
|-- random_forest_results.csv
|-- gradient_boosting_results.csv
|-- cross_validation_results.csv
|-- grid_search_results.csv
|-- learning_curve_results.csv
|-- feature_importance.csv
|-- roc_curve.png
|-- feature_importance.png
`-- learning_curve.png
```

## How to Run

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Then run:

```bash
python advanced_models.py
```

Or open `part3.ipynb` in JupyterLab and run all cells.

## Decision Tree

First, I trained a Decision Tree with its default settings. The training and test accuracy are saved in `decision_tree_results.csv`. A default tree can become very deep and remember the training data too closely. This is called overfitting. It normally shows as very high training accuracy but lower test accuracy.

The default tree achieved **98.3% training accuracy** but only **87.3% test accuracy**, confirming severe overfitting.

## Controlled Tree

I trained another tree with `max_depth=5` and `min_samples_split=20`. `max_depth` limits how many levels the tree can grow. `min_samples_split` means a node needs at least 20 samples before splitting. These settings make the tree simpler and can reduce overfitting.

The controlled tree achieved **93.2% training accuracy** and **92.9% test accuracy** with ROC AUC of **0.9427**, showing much better generalization than the default tree.

## Gini vs Entropy

I trained Decision Trees using both `criterion="gini"` and `criterion="entropy"`. Their test accuracy is in `decision_tree_results.csv`.

Gini impurity is:

```text
Gini = 1 - sum(p_i^2)
```

Entropy is:

```text
Entropy = -sum(p_i * log2(p_i))
```

When Gini is 0, all samples in that node are from one class. This means the node is completely pure.

Results:
- **Gini criterion:** 87.3% test accuracy, 0.8727 ROC AUC
- **Entropy criterion:** 89.2% test accuracy, 0.8916 ROC AUC

Entropy performed slightly better on this dataset.

## Random Forest

The Random Forest uses `n_estimators=100`, `max_depth=10`, and `random_state=42`. It achieved **96.3% training accuracy**, **94.0% test accuracy**, and **0.9588 ROC AUC**.

## Feature Importance

The Random Forest gives an importance score for every feature. The full table is saved in `feature_importance.csv`. The **Top 5 most important features** are:

| Feature | Importance |
|---------|------------|
| age | 0.4950 |
| smoker_yes | 0.3176 |
| bmi | 0.1059 |
| children | 0.0436 |
| sex_male | 0.0150 |

**Age** is by far the most important predictor, accounting for nearly 50% of the model's decision-making. Smoker status is the second most critical feature at 32%. These two features alone account for over 80% of the model's predictive power.

## Bagging

Random Forest uses bagging. It trains many decision trees on different random samples of the training data and combines their answers. This usually makes predictions more stable than one decision tree.

Bootstrap sampling means each tree is trained on a sample made by randomly choosing training rows with replacement. A row can be chosen more than once, while some rows may not be chosen for that tree. Random feature selection means each split checks only a random subset of features. This helps make the trees different from each other.

## Feature Ablation

For feature ablation, I removed the five lowest important features (`region_northwest`, `region_southwest`, `region_southeast`, `sex_male`, `children`) and trained another Random Forest.

**Results:**
- **Full Random Forest:** Test AUC = **0.9588**, Test Accuracy = **94.0%**
- **Reduced Random Forest:** Test AUC = **0.9433**, Test Accuracy = **89.2%**

**Impact:** Removing the five least important features caused a **0.0155 decrease in AUC** (1.6% relative drop) and a **4.8% absolute drop in accuracy**. While the model still performs reasonably well, removing these features significantly affected performance. In production, a more careful feature selection process would be recommended to minimize this impact.

## Gradient Boosting

I trained `GradientBoostingClassifier` with `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, and `random_state=42`. 

**Results:**
- **Training Accuracy:** 95.4%
- **Test Accuracy:** 94.0%
- **ROC AUC:** **0.9627** (highest among all single models)

The Gradient Boosting model achieved the highest ROC AUC score overall, indicating excellent performance in separating the two classes.

## Cross Validation

I used `StratifiedKFold` with 5 folds, shuffle enabled, and `random_state=42`. Logistic Regression, Controlled Decision Tree, Random Forest, and Gradient Boosting were compared using ROC AUC. Stratified folds keep the class balance similar in every fold.

**Cross-Validation Results (5-Fold ROC AUC):**

| Model | Mean ROC AUC | Std Dev |
|-------|-------------:|--------:|
| Logistic Regression | 0.9476 | 0.0146 |
| Controlled Decision Tree | 0.9342 | 0.0116 |
| Random Forest | 0.9495 | 0.0136 |
| Gradient Boosting | **0.9509** | **0.0105** |

Gradient Boosting has the highest mean cross-validation AUC and the lowest standard deviation, indicating both strong performance and excellent stability across folds.

## GridSearchCV

I used `GridSearchCV` with a Random Forest pipeline. The grid has 3 choices for `n_estimators`, 3 choices for `max_depth`, and 2 choices for `min_samples_leaf`. This gives `3 x 3 x 2 = 18` parameter combinations.

**Best Parameters Found:**
```python
{
    'model__max_depth': None,
    'model__min_samples_leaf': 1,
    'model__n_estimators': 200
}
```

**Best Cross-Validation Score:** 0.9484

**Total Combinations Evaluated:** 18

The optimal configuration uses 200 trees with unlimited depth and minimal leaf samples, suggesting that the training data supports a more complex model when properly regularized through cross-validation.

GridSearch tries every combination in the grid. RandomizedSearch tries only a selected number of random combinations, so it can be faster for a very large grid.

## Pipeline

The final pipeline contains `SimpleImputer`, `StandardScaler`, and `RandomForestClassifier`. A pipeline keeps preprocessing and the model together. This is useful because the same steps are used during training and prediction.

## Learning Curve

The learning curve uses 20%, 40%, 60%, 80%, and 100% of the training data. It reports mean training AUC and test AUC.

**Results:**

| Training Size | Training AUC | Test AUC |
|:-------------:|:------------:|:--------:|
| 213 | 1.0000 | 0.9432 |
| 427 | 0.9999 | 0.9458 |
| 641 | 0.9999 | 0.9498 |
| 855 | 1.0000 | 0.9481 |
| 1069 | 1.0000 | 0.9512 |

**Model Diagnosis:** The model appears to be **capacity-limited** (has high bias). The training AUC remains at ~1.0 across all training sizes while test AUC plateaus around 0.95. There is a persistent gap between training and test performance, indicating that adding more data will not significantly improve the model. Instead, the model would benefit from increased complexity or better feature engineering. The stable test AUC suggests the current model is well-suited to the dataset.

## Model Serialization

The best GridSearch pipeline is saved using:

```python
joblib.dump(best_pipeline, "best_model.pkl")
```

The script loads `best_model.pkl` again and predicts two test rows to check that the saved model works.

**Model Reload Validation:**

| Sample Index | Original Prediction | Reloaded Prediction | Match |
|:------------:|:-------------------:|:-------------------:|:-----:|
| 899 | 0 | 0 | ✓ |
| 1063 | 0 | 0 | ✓ |

✅ **Model serialization confirmed working.** The reloaded model produces identical predictions to the original model.

## Final Model Comparison

| Model | Test AUC | 5-fold Mean AUC | 5-fold Std |
|-------|:--------:|:---------------:|:----------:|
| Logistic Regression | — | 0.9476 | 0.0146 |
| Controlled Decision Tree | 0.9427 | 0.9342 | 0.0116 |
| Random Forest | 0.9588 | 0.9495 | 0.0136 |
| Gradient Boosting | **0.9627** | **0.9509** | **0.0105** |
| GridSearch Random Forest Pipeline | 0.9538 | 0.9484 | — |

ROC AUC is useful here because it measures how well the model separates both classes across many thresholds.

## Recommendation

**I recommend the Gradient Boosting classifier as the final model** for the following reasons:

1. **Test AUC Performance:** Gradient Boosting achieved the highest test ROC AUC of **0.9627**, outperforming all other single models. This indicates superior ability to distinguish between high and low charges.

2. **Cross-Validation Stability:** In 5-fold cross-validation, Gradient Boosting maintained a mean ROC AUC of **0.9509** with the **lowest standard deviation (0.0105)**. This demonstrates exceptional stability and generalization across different data splits, indicating the model is robust and unlikely to overfit.

3. **Consistency:** The small gap between Gradient Boosting's test AUC (0.9627) and cross-validation mean AUC (0.9509) suggests the model generalizes well to unseen data.

While the GridSearch Random Forest pipeline achieved competitive results (0.9538 test AUC, 0.9484 CV AUC), Gradient Boosting's superior performance on both metrics and its exceptional fold-to-fold consistency make it the most reliable choice for production deployment.

## Future Improvements

In the future, I would try more parameter values, use more data, test feature interactions such as BMI and smoker status, and compare models with a separate validation set. I would also check whether the model performs equally well for different groups of people.
