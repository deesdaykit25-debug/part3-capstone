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
part3/
|-- cleaned_data.csv
|-- advanced_models.py
|-- part3.ipynb
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- best_model.pkl
|-- plots/
|   |-- roc_curve.png
|   |-- feature_importance.png
|   `-- learning_curve.png
`-- outputs/
    |-- decision_tree_results.csv
    |-- random_forest_results.csv
    |-- gradient_boosting_results.csv
    |-- cross_validation_results.csv
    |-- grid_search_results.csv
    |-- learning_curve_results.csv
    `-- feature_importance.csv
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

First, I trained a Decision Tree with its default settings. The training and test accuracy are saved in `outputs/decision_tree_results.csv`. A default tree can become very deep and remember the training data too closely. This is called overfitting. It normally shows as very high training accuracy but lower test accuracy.

## Controlled Tree

I trained another tree with `max_depth=5` and `min_samples_split=20`. `max_depth` limits how many levels the tree can grow. `min_samples_split` means a node needs at least 20 samples before splitting. These settings make the tree simpler and can reduce overfitting. The comparison with the default tree is in `outputs/decision_tree_results.csv`.

## Gini vs Entropy

I trained Decision Trees using both `criterion="gini"` and `criterion="entropy"`. Their test accuracy is in `outputs/decision_tree_results.csv`.

Gini impurity is:

```text
Gini = 1 - sum(p_i^2)
```

Entropy is:

```text
Entropy = -sum(p_i * log2(p_i))
```

When Gini is 0, all samples in that node are from one class. This means the node is completely pure.

## Random Forest

The Random Forest uses `n_estimators=100`, `max_depth=10`, and `random_state=42`. Its training accuracy, test accuracy, and ROC AUC are saved in `outputs/random_forest_results.csv`.

## Feature Importance

The Random Forest gives an importance score for every feature. The full table is saved in `outputs/feature_importance.csv`, and the top five features are shown in `plots/feature_importance.png`. Higher importance means that feature helped the forest more while making splits.

## Bagging

Random Forest uses bagging. It trains many decision trees on different random samples of the training data and combines their answers. This usually makes predictions more stable than one decision tree.

Bootstrap sampling means each tree is trained on a sample made by randomly choosing training rows with replacement. A row can be chosen more than once, while some rows may not be chosen for that tree. Random feature selection means each split checks only a random subset of features. This helps make the trees different from each other.

## Feature Ablation

For feature ablation, I removed the five lowest important features and trained another Random Forest. The full and reduced ROC AUC values are in `outputs/random_forest_results.csv`. In production, removing low-value features can make data collection and prediction simpler. However, a small drop in AUC may not be acceptable if the model needs the best possible accuracy.

## Gradient Boosting

I trained `GradientBoostingClassifier` with `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, and `random_state=42`. Its training accuracy, test accuracy, and ROC AUC are saved in `outputs/gradient_boosting_results.csv`. The Random Forest and Gradient Boosting ROC curves are in `plots/roc_curve.png`.

## Cross Validation

I used `StratifiedKFold` with 5 folds, shuffle enabled, and `random_state=42`. Logistic Regression, Controlled Decision Tree, Random Forest, and Gradient Boosting were compared using ROC AUC. The average score and standard deviation are saved in `outputs/cross_validation_results.csv`. Stratified folds keep the class balance similar in every fold.

## GridSearchCV

I used `GridSearchCV` with a Random Forest pipeline. The grid has 3 choices for `n_estimators`, 3 choices for `max_depth`, and 2 choices for `min_samples_leaf`. This gives `3 x 3 x 2 = 18` parameter combinations. The best parameters and all tested scores are saved in `outputs/grid_search_results.csv`.

GridSearch tries every combination in the grid. RandomizedSearch tries only a selected number of random combinations, so it can be faster for a very large grid.

## Pipeline

The final pipeline contains `SimpleImputer`, `StandardScaler`, and `RandomForestClassifier`. A pipeline keeps preprocessing and the model together. This is useful because the same steps are used during training and prediction.

## Learning Curve

The learning curve uses 20%, 40%, 60%, 80%, and 100% of the training data. It reports mean training AUC and test AUC in `outputs/learning_curve_results.csv`. The chart is saved in `plots/learning_curve.png`. If the test score improves with more data, collecting more data may help the model.

## Model Serialization

The best GridSearch pipeline is saved using:

```python
joblib.dump(best_pipeline, "best_model.pkl")
```

The script loads `best_model.pkl` again and predicts two test rows to check that the saved model works.

## Final Model Comparison

Use the generated output files to fill in and compare the final scores after running the script.

| Model | Test AUC | 5-fold Mean AUC | 5-fold Std AUC |
| --- | --- | --- | --- |
| Logistic Regression | `outputs/cross_validation_results.csv` | `outputs/cross_validation_results.csv` | `outputs/cross_validation_results.csv` |
| Controlled Decision Tree | `outputs/decision_tree_results.csv` | `outputs/cross_validation_results.csv` | `outputs/cross_validation_results.csv` |
| Random Forest | `outputs/random_forest_results.csv` | `outputs/cross_validation_results.csv` | `outputs/cross_validation_results.csv` |
| Gradient Boosting | `outputs/gradient_boosting_results.csv` | `outputs/cross_validation_results.csv` | `outputs/cross_validation_results.csv` |

ROC AUC is useful here because it measures how well the model separates both classes across many thresholds.

## Recommendation

I would choose the GridSearch Random Forest pipeline as the final saved model because it checks several Random Forest settings and keeps preprocessing with the model. The final choice should be confirmed by comparing its score with the Gradient Boosting score in the saved result files.

## Future Improvements

In the future, I would try more parameter values, use more data, test feature interactions such as BMI and smoker status, and compare models with a separate validation set. I would also check whether the model performs equally well for different groups of people.
