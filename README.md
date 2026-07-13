# Part 3 - Advanced Machine Learning Models, Ensemble Methods and Model Pipeline

**Project:** Insurance Charges Prediction

**Part:** 3 – Advanced Modeling, Ensemble Learning, Hyperparameter Tuning and Model Pipeline

---

# Project Overview

This project is the third part of the Insurance Charges Prediction project.

In Part 1, the dataset was cleaned and explored.

In Part 2, regression and classification models were created using Linear Regression, Ridge Regression and Logistic Regression.

In this part, advanced machine learning models are used to compare different algorithms and identify the best model for predicting insurance charges.

The project also demonstrates ensemble learning, cross validation, hyperparameter tuning, feature importance analysis, learning curves and model serialization.

The entire project is written using beginner-friendly Python code and follows a complete machine learning workflow.

---

# Dataset

The project uses the cleaned dataset generated in Part 1.

File used:

```
cleaned_data.csv
```

The dataset contains information such as

- Age
- Sex
- BMI
- Children
- Smoker
- Region
- Charges

The dataset has already been cleaned and contains no missing values.

---

# Project Objectives

The objectives of this project are:

- Build Decision Tree models
- Compare constrained and unconstrained trees
- Compare Gini and Entropy splitting methods
- Train Random Forest model
- Train Gradient Boosting model
- Perform Feature Importance analysis
- Perform Feature Ablation study
- Compare models using Cross Validation
- Perform Hyperparameter Tuning using GridSearchCV
- Build a complete Scikit-Learn Pipeline
- Generate Learning Curve
- Save the best model
- Reload the saved model
- Compare all models and recommend the best one

---

# Libraries Used

The following Python libraries were used.

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- joblib

---

# Folder Structure

```
part3/

│
├── cleaned_data.csv
├── advanced_models.py
├── part3.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── best_model.pkl
│
├── outputs/
│   ├── decision_tree_results.csv
│   ├── random_forest_results.csv
│   ├── gradient_boosting_results.csv
│   ├── cross_validation_results.csv
│   ├── feature_importance.csv
│   ├── learning_curve_results.csv
│   ├── grid_search_results.csv
│   ├── summary_model_comparison.csv
│   └── model_reload_validation.csv
│
└── plots/
    ├── roc_curve.png
    ├── feature_importance.png
    └── learning_curve.png
```

---

# Data Preparation

The cleaned dataset is loaded using Pandas.

The target variable for classification is created as

```python
y_clf = (charges > charges.median()).astype(int)
```

If the insurance charge is greater than the median value, the class becomes 1.

Otherwise it becomes 0.

Categorical variables are converted using One Hot Encoding.

The dataset is divided into training data and testing data.

The training data is used to train the models.

The testing data is used only for evaluation.

---

# Feature Scaling

StandardScaler is used for scaling.

The scaler is fitted only on the training data.

After fitting, the same scaler is used to transform the testing data.

This prevents Data Leakage.

If scaling is done before splitting the dataset, information from the testing data may leak into the training process, which can give unrealistic performance.

---

# Decision Tree (Default)

The first model is a default Decision Tree.

No restrictions are applied.

Parameters:

- max_depth = None
- criterion = Gini

Training Accuracy

The training accuracy is reported after fitting the model.

Testing Accuracy

The testing accuracy is also reported.

### Overfitting

The default Decision Tree usually gives very high training accuracy.

However, the testing accuracy is lower.

This indicates overfitting.

Decision Trees are called high variance models because they try to perfectly fit the training data.

Each split is chosen greedily.

Once a split is made, it is not reconsidered later.

---

# Controlled Decision Tree

A second Decision Tree is trained with

- max_depth = 5
- min_samples_split = 20

This reduces overfitting.

### max_depth

The maximum depth controls how deep the tree can grow.

A smaller depth reduces variance but may increase bias.

### min_samples_split

This parameter prevents splitting nodes that contain very few samples.

It reduces unnecessary splits caused by noise.

The controlled tree usually has a smaller difference between training and testing accuracy.

---

# Gini vs Entropy

Two Decision Tree models are compared.

Model 1

```
criterion = "gini"
```

Model 2

```
criterion = "entropy"
```

## Gini Formula

```
Gini = 1 − Σ(pi²)
```

## Entropy Formula

```
Entropy = − Σ(pi log₂(pi))
```

If Gini equals zero,

all samples inside that node belong to the same class.

This means the node is completely pure.

---

# Random Forest

Random Forest is an ensemble learning algorithm.

Instead of building only one tree,

it builds many Decision Trees.

The final prediction is obtained by majority voting.

Model Parameters

- n_estimators = 100
- max_depth = 10
- random_state = 42

The following metrics are reported.

- Training Accuracy
- Testing Accuracy
- ROC-AUC Score

---

# Bagging

Random Forest uses Bagging.

Bagging means Bootstrap Aggregating.

Each tree receives a random sample of the training dataset.

Sampling is done with replacement.

Some rows may appear multiple times.

Some rows may not appear.

At every split,

Random Forest also chooses only a random subset of features.

This reduces correlation between trees.

Finally,

all tree predictions are averaged.

This reduces variance and improves generalization.

---

# Feature Importance

Random Forest calculates Feature Importance.

Feature importance measures how useful each feature is while making decisions.

The importance is calculated using the average reduction in Gini impurity over all trees.

The top five important features are displayed.

Feature importance is different from Linear Regression coefficients.

Regression coefficients show the direction and size of change.

Feature importance only measures how useful the feature is.

---

# Feature Ablation Study

The five least important features are identified.

A second Random Forest model is trained after removing those features.

Two ROC-AUC scores are compared.

- Full Model
- Reduced Model

If the reduced model gives similar performance,

those removed features contribute very little.

A simpler model is easier to deploy,

requires less maintenance,

and may perform almost the same.

---

# Gradient Boosting

Gradient Boosting is another ensemble learning method.

Instead of building trees independently,

each new tree tries to correct the errors made by previous trees.

Parameters

- n_estimators = 100
- learning_rate = 0.1
- max_depth = 3
- random_state = 42

The following metrics are reported.

- Training Accuracy
- Testing Accuracy
- ROC-AUC

---

# Cross Validation

Five Fold Stratified Cross Validation is performed.

```
StratifiedKFold

n_splits = 5

shuffle = True

random_state = 42
```

The following models are compared.

- Logistic Regression
- Controlled Decision Tree
- Random Forest
- Gradient Boosting

Mean ROC-AUC

Standard Deviation

Both are reported.

Cross Validation is more reliable than one train-test split because every sample gets a chance to appear in both training and testing sets.

---

# Hyperparameter Tuning

GridSearchCV is used.

The following parameters are tested.

- n_estimators

50

100

200

- max_depth

5

10

None

- min_samples_leaf

1

5

The total number of combinations is

```
3 × 3 × 2 = 18
```

Five Fold Cross Validation is used.

Therefore

```
18 × 5 = 90

model fits
```

Grid Search checks every combination.

Randomized Search checks only selected combinations.

Grid Search is slower but more thorough.

---

# Machine Learning Pipeline

A complete Scikit-Learn Pipeline is used.

Pipeline includes

- SimpleImputer
- StandardScaler
- RandomForestClassifier

Using a Pipeline makes preprocessing automatic and prevents mistakes.

---

# Learning Curve

The best pipeline is trained using

- 20%
- 40%
- 60%
- 80%
- 100%

of the training dataset.

Training ROC-AUC

Testing ROC-AUC

are reported.

Usually,

training performance decreases slightly,

while testing performance improves as more data becomes available.

If testing performance still increases,

more data may improve the model.

If it stops increasing,

the model has reached its capacity.

---

# Model Serialization

The best trained pipeline is saved as

```
best_model.pkl
```

The saved model is loaded again using

```python
joblib.load()
```

Predictions are made on two manually created examples.

This confirms that the saved model works correctly.

---

# Output Files

The project automatically generates

- decision_tree_results.csv
- random_forest_results.csv
- gradient_boosting_results.csv
- cross_validation_results.csv
- feature_importance.csv
- learning_curve_results.csv
- grid_search_results.csv
- summary_model_comparison.csv
- model_reload_validation.csv

---

# Generated Plots

The following plots are generated.

- ROC Curve
- Feature Importance
- Learning Curve

All plots are saved inside the **plots** folder.

---

# Model Comparison

The README includes a comparison table showing

- Test ROC-AUC
- Five Fold Mean ROC-AUC
- Five Fold Standard Deviation

for

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

The model with the highest ROC-AUC is recommended for deployment.

---

# Conclusion

In this project, several advanced machine learning models were trained and compared.

Decision Trees showed signs of overfitting.

Random Forest reduced overfitting by combining many trees.

Gradient Boosting also performed well by correcting previous errors.

Cross Validation provided a more reliable estimate of model performance.

GridSearchCV helped identify the best model parameters.

The best model was saved using Joblib and successfully reloaded.

Overall, Random Forest with tuned parameters gave the best balance between accuracy, robustness and generalization.

---

# Future Improvements

The project can be improved by

- Trying XGBoost
- Trying LightGBM
- Trying CatBoost
- Using larger datasets
- Performing feature engineering
- Using RandomizedSearchCV
- Deploying the model using Flask or FastAPI
- Creating a web application for prediction

---

# How to Run

Install the required libraries.

```
pip install -r requirements.txt
```

Run the Python script.

```
python advanced_models.py
```

Or open the notebook.

```
part3.ipynb
```

Run all cells from top to bottom.

The project will automatically generate all CSV files, plots and the saved model.
