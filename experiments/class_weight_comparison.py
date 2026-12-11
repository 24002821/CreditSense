# This file contains the class weight comparison between the models (balanced and not)
#  Import the libraries needed to compare the model
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# Import existing data preparation and preprocessing functions
from train_model import prepare_data
from preprocessing import MissingValueHandler, create_preprocessor

# Import existing model pipelines
from logistic_regression import create_logistic_regression_pipeline
from random_forest import create_random_forest_pipeline

# Prepare development and testing datasets
# Only use development data for this comparison
# The testing data remains untouched until final evaluation
X_dev, X_test, y_dev, y_test = prepare_data()

# Creating five stratified cross validation folds
# This keeps approximately the same percentage of defaults and non defaults in each fold.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define metrics to be compared
scoring = {
    "accuracy": "accuracy",  # Accuracy measures the proportion of correct predictions
    "precision": "precision", # Precision measures how many applicants predicted to default actually defaulted
    "recall": "recall",  # Recall measures how many actual defaults the model correctly identified
    "f1": "f1", # F1-score balances precision and recall
    "roc_auc": "roc_auc", # ROC-AUC measures how well the model separates defaults from non defaults across different thresholds
    "average_precision": "average_precision" # Average precision summarises precision and recall across different thresholds
}

# Create a class weighted Logistic Regression pipeline
# Balanced class weights give more importance to the minority class
balanced_logistic_regression = Pipeline(steps=[
    ("missing_values", MissingValueHandler()),
    ("preprocessing", create_preprocessor(X_dev)),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Create a class weighted random forest pipeline
# Balanced class weights increases the importance of default cases without duplicating or removing applications
balanced_random_forest = Pipeline(steps=[
    ("missing_values", MissingValueHandler()),
    ("preprocessing", create_preprocessor(X_dev)),
    ("model", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Store original and class weighted models
# We use same dev data and cross validation folds to make the comparison fair
models = {
    "Logistic Regression - Original":
        create_logistic_regression_pipeline(X_dev),

    "Logistic Regression - Balanced":
        balanced_logistic_regression,

    "Random Forest - Original":
        create_random_forest_pipeline(X_dev),

    "Random Forest - Balanced":
        balanced_random_forest
}

# Store the results
results = []

# Train and evaluate model using five fold crossvalidation
for model_name, model in models.items():

    print(f"\nEvaluating: {model_name}")

    cv_results = cross_validate(
        model,
        X_dev,
        y_dev,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    # Calculate the mean and standard deviation for each metric
    # The mean shows the average performance across the five folds
    # The standard deviation shows how much the results vary
    results.append({
        "Model": model_name,
        "Accuracy": cv_results["test_accuracy"].mean(),
        "Precision": cv_results["test_precision"].mean(),
        "Recall": cv_results["test_recall"].mean(),
        "F1-score": cv_results["test_f1"].mean(),
        "ROC-AUC": cv_results["test_roc_auc"].mean(),
        "Average Precision": cv_results["test_average_precision"].mean(),
        "F1 Std": cv_results["test_f1"].std(),
        "ROC-AUC Std": cv_results["test_roc_auc"].std()
    })

# Converting results in a table.
results_df = pd.DataFrame(results)

# Ptrints comparison results. and rounds to 3 decimal places
print("\nClass weight comparison results")
print(results_df.round(3).to_string(index=False))

# Save the results in a separate file so they can be used in the assignment report 
results_df.to_csv("results/class_weight_comparison_results.csv", index=False)
