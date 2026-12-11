# This file comparesd both threshold and class weight comparison to evaluate which is better

# Import the libraries needed for model evaluation
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Import existing preparation and preprocessing functions
from train_model import prepare_data
from preprocessing import MissingValueHandler, create_preprocessor

# Import original model pipelines
from logistic_regression import create_logistic_regression_pipeline
from random_forest import create_random_forest_pipeline
from gradient_boosting import create_gradient_boosting_pipeline

# Prepare development and testing datasets
# Only development data will be used in this comparison
X_dev, X_test, y_dev, y_test = prepare_data()

# Create five stratified cross validation folds
# Stratification keeps the percentage of defaults similar in each fold
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Thresholds wanted to investigate
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]

# Create balanced logistic regression pipeline
balanced_logistic_regression = Pipeline(steps=[
    ("missing_values", MissingValueHandler()),
    ("preprocessing", create_preprocessor(X_dev)),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Creating balanced random forest pipeline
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

# Store original and balanced models
models = {
    "Logistic Regression - Original":
        create_logistic_regression_pipeline(X_dev),

    "Logistic Regression - Balanced":
        balanced_logistic_regression,

    "Random Forest - Original":
        create_random_forest_pipeline(X_dev),

    "Random Forest - Balanced":
        balanced_random_forest,

    "Gradient Boosting - Original":
        create_gradient_boosting_pipeline(X_dev)
}

# Store results for each model, threshold and folds
results = []

# Evaluate all model
for model_name, model in models.items():

    print(f"\nEvaluating: {model_name}")

    # Evaluate thresholds using the same five folds
    for fold_number, (train_index, validation_index) in enumerate(
        cv.split(X_dev, y_dev), start=1
    ):

        # Separate training and validation data for this fold
        X_train = X_dev.iloc[train_index]
        X_validation = X_dev.iloc[validation_index]

        y_train = y_dev.iloc[train_index]
        y_validation = y_dev.iloc[validation_index]

        # Clone the pipeline so every fold uses a fresh model
        fold_model = clone(model)

        # Train only on the current training fold
        # Missing value handling and scaling happen inside the pipeline
        fold_model.fit(X_train, y_train)

        # Predict default probabilities for validation fold
        probabilities = fold_model.predict_proba(X_validation)[:, 1]

        # Test each threshold using the same predicted probabilities
        for threshold in thresholds:

            # Convert probabilities into default or no default predictions
            predictions = (probabilities >= threshold).astype(int)

            # Calculate the confusion matrix
            tn, fp, fn, tp = confusion_matrix(
                y_validation,
                predictions,
                labels=[0, 1]
            ).ravel()

            # Calculate evaluation metrics
            accuracy = accuracy_score(y_validation, predictions)
            precision = precision_score(
                y_validation, predictions, zero_division=0
            )
            recall = recall_score(
                y_validation, predictions, zero_division=0
            )
            f1 = f1_score(
                y_validation, predictions, zero_division=0
            )

            # Save the results for this fold
            results.append({
                "Model": model_name,
                "Threshold": threshold,
                "Fold": fold_number,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1,
                "False Positives": fp,
                "False Negatives": fn 
            })


# Convert fold results into a DataFrame.
results_df = pd.DataFrame(results)

# Calculate the mean and standard deviation for each model and threshold
summary_df = results_df.groupby(
    ["Model", "Threshold"]
).agg(
    Accuracy=("Accuracy", "mean"),  # Accuracy measures the proportion of correct predictions
    Precision=("Precision", "mean"), # Precision measures how many applicants predicted to default actually defaulted
    Recall=("Recall", "mean"),  # Recall measures how many actual defaults the model correctly identified
    F1_score=("F1-score", "mean"), # F1 score balances precision and recall
    F1_std=("F1-score", "std"),
    False_Positives=("False Positives", "sum"),  # Model predicts that an applicant will default, but they would actually repay their loan
    False_Negatives=("False Negatives", "sum")   # Model predicts that an applicant will not default, but they actually do
).reset_index()

# Prints the results to 3 decimal points
print("\nCombined class weight and threshold comparison")
print(summary_df.round(3).to_string(index=False))

# Identify the highest mean F1 score for each model
# This is an exploratory comparison, not final model selection
best_results = summary_df.loc[
    summary_df.groupby("Model")["F1_score"].idxmax()
]

print("\nBest threshold for each model (by mean F1 score)")
print(best_results.round(3).to_string(index=False))


# Save the individual fold results in a separate file
results_df.to_csv(
    "results/combined_comparison_folds.csv",
    index=False
)

# Save the summary results in a separate file
summary_df.to_csv(
    "results/combined_comparison_results.csv",
    index=False
)
