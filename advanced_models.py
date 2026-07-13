"""Part 3: beginner-friendly advanced classification models for insurance charges."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


PROJECT_FOLDER = Path(__file__).resolve().parent
PLOTS_FOLDER = PROJECT_FOLDER / "plots"
OUTPUTS_FOLDER = PROJECT_FOLDER / "outputs"


def make_data():
    """Load the cleaned data and make the same features as Part 2."""
    data = pd.read_csv(PROJECT_FOLDER / "cleaned_data.csv")
    charges = data["charges"]
    x_data = data.drop(columns="charges")
    x_data = pd.get_dummies(x_data, columns=["sex", "smoker", "region"], drop_first=True)
    y_clf = (charges > charges.median()).astype(int)
    return x_data, y_clf


def get_split(x_data, y_clf):
    """Use the required split and scale only with training data."""
    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_clf, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train, x_test, y_train, y_test, x_train_scaled, x_test_scaled


def add_result(rows, model_name, model, x_train, x_test, y_train, y_test):
    """Add simple accuracy and AUC results for one model."""
    train_accuracy = accuracy_score(y_train, model.predict(x_train))
    test_accuracy = accuracy_score(y_test, model.predict(x_test))
    test_auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    rows.append({"model": model_name, "training_accuracy": train_accuracy,
                 "test_accuracy": test_accuracy, "roc_auc": test_auc})


def save_roc_plot(y_test, random_probabilities, boost_probabilities):
    """Save a ROC chart for the two ensemble models."""
    random_fpr, random_tpr, _ = roc_curve(y_test, random_probabilities)
    boost_fpr, boost_tpr, _ = roc_curve(y_test, boost_probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(random_fpr, random_tpr, label="Random Forest")
    plt.plot(boost_fpr, boost_tpr, label="Gradient Boosting")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_FOLDER / "roc_curve.png", dpi=300)
    plt.close()


def main():
    """Run all Part 3 tasks and save the requested files."""
    PLOTS_FOLDER.mkdir(exist_ok=True)
    OUTPUTS_FOLDER.mkdir(exist_ok=True)
    x_data, y_clf = make_data()
    x_train, x_test, y_train, y_test, x_train_scaled, x_test_scaled = get_split(x_data, y_clf)

    # Tasks 1, 2 and 3: Decision Trees.
    tree_rows = []
    default_tree = DecisionTreeClassifier(random_state=42)
    default_tree.fit(x_train, y_train)
    add_result(tree_rows, "Default Decision Tree", default_tree, x_train, x_test, y_train, y_test)

    controlled_tree = DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42)
    controlled_tree.fit(x_train, y_train)
    add_result(tree_rows, "Controlled Decision Tree", controlled_tree, x_train, x_test, y_train, y_test)

    gini_tree = DecisionTreeClassifier(criterion="gini", random_state=42)
    gini_tree.fit(x_train, y_train)
    add_result(tree_rows, "Decision Tree (Gini)", gini_tree, x_train, x_test, y_train, y_test)

    entropy_tree = DecisionTreeClassifier(criterion="entropy", random_state=42)
    entropy_tree.fit(x_train, y_train)
    add_result(tree_rows, "Decision Tree (Entropy)", entropy_tree, x_train, x_test, y_train, y_test)
    pd.DataFrame(tree_rows).to_csv(OUTPUTS_FOLDER / "decision_tree_results.csv", index=False)

    # Task 4: Random Forest and feature importance.
    random_forest = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    random_forest.fit(x_train, y_train)
    forest_rows = []
    add_result(forest_rows, "Full Random Forest", random_forest, x_train, x_test, y_train, y_test)
    importance_table = pd.DataFrame({"feature": x_data.columns,
                                     "importance": random_forest.feature_importances_})
    importance_table = importance_table.sort_values("importance", ascending=False)
    importance_table.to_csv(OUTPUTS_FOLDER / "feature_importance.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=importance_table.head(5), x="importance", y="feature", color="steelblue")
    plt.title("Top 5 Random Forest Feature Importances")
    plt.tight_layout()
    plt.savefig(PLOTS_FOLDER / "feature_importance.png", dpi=300)
    plt.close()

    # Task 4b: remove the five lowest important features.
    lowest_features = importance_table.tail(5)["feature"].tolist()
    x_train_reduced = x_train.drop(columns=lowest_features)
    x_test_reduced = x_test.drop(columns=lowest_features)
    reduced_forest = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    reduced_forest.fit(x_train_reduced, y_train)
    add_result(forest_rows, "Reduced Random Forest", reduced_forest,
               x_train_reduced, x_test_reduced, y_train, y_test)
    pd.DataFrame(forest_rows).to_csv(OUTPUTS_FOLDER / "random_forest_results.csv", index=False)

    # Task 5: Gradient Boosting.
    gradient_boosting = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                   max_depth=3, random_state=42)
    gradient_boosting.fit(x_train, y_train)
    boost_rows = []
    add_result(boost_rows, "Gradient Boosting", gradient_boosting, x_train, x_test, y_train, y_test)
    pd.DataFrame(boost_rows).to_csv(OUTPUTS_FOLDER / "gradient_boosting_results.csv", index=False)
    save_roc_plot(y_test, random_forest.predict_proba(x_test)[:, 1],
                  gradient_boosting.predict_proba(x_test)[:, 1])

    # Task 6: five-fold cross validation using ROC AUC.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cross_models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                         ("model", LogisticRegression(max_iter=1000))]),
        "Controlled Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_split=20, random_state=42
        ),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                          max_depth=3, random_state=42),
    }
    cross_rows = []
    for model_name, model in cross_models.items():
        scores = cross_val_score(model, x_data, y_clf, cv=folds, scoring="roc_auc")
        cross_rows.append({"model": model_name, "mean_roc_auc": scores.mean(),
                           "standard_deviation": scores.std()})
    pd.DataFrame(cross_rows).to_csv(OUTPUTS_FOLDER / "cross_validation_results.csv", index=False)

    # Task 7: Pipeline and GridSearchCV. There are 3 x 3 x 2 = 18 combinations.
    best_pipeline = Pipeline([
        ("imputer", SimpleImputer()),
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    parameter_grid = {
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [5, 10, None],
        "model__min_samples_leaf": [1, 5],
    }
    grid_search = GridSearchCV(best_pipeline, parameter_grid, cv=folds, scoring="roc_auc", n_jobs=-1)
    grid_search.fit(x_train, y_train)
    best_pipeline = grid_search.best_estimator_
    grid_table = pd.DataFrame(grid_search.cv_results_)
    grid_table[["params", "mean_test_score", "rank_test_score"]].sort_values("rank_test_score").to_csv(
        OUTPUTS_FOLDER / "grid_search_results.csv", index=False
    )
    print("Best parameters:", grid_search.best_params_)
    print("Best cross-validation AUC:", round(grid_search.best_score_, 4))

    # Task 8: Learning curve using ROC AUC.
    sizes, train_scores, test_scores = learning_curve(
        best_pipeline, x_data, y_clf, cv=folds, scoring="roc_auc",
        train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0], n_jobs=-1
    )
    learning_table = pd.DataFrame({"training_size": sizes,
                                   "training_auc": train_scores.mean(axis=1),
                                   "test_auc": test_scores.mean(axis=1)})
    learning_table.to_csv(OUTPUTS_FOLDER / "learning_curve_results.csv", index=False)
    plt.figure(figsize=(7, 5))
    plt.plot(sizes, learning_table["training_auc"], marker="o", label="Training AUC")
    plt.plot(sizes, learning_table["test_auc"], marker="o", label="Test AUC")
    plt.xlabel("Training examples")
    plt.ylabel("ROC AUC")
    plt.title("Learning Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_FOLDER / "learning_curve.png", dpi=300)
    plt.close()

    # Task 9: save, load and test the selected pipeline.
    joblib.dump(best_pipeline, PROJECT_FOLDER / "best_model.pkl")
    loaded_model = joblib.load(PROJECT_FOLDER / "best_model.pkl")
    sample_rows = x_test.head(2)
    sample_predictions = loaded_model.predict(sample_rows)
    print("Predictions for two sample rows:", sample_predictions)
    print("Top 5 features:")
    print(importance_table.head(5).to_string(index=False))
    print("All Part 3 outputs were saved successfully.")


if __name__ == "__main__":
    main()
