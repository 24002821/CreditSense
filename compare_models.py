# Comparison of the models

import pandas as pd # Used to organise model comparison results into a table
from sklearn.model_selection import StratifiedKFold, cross_validate # Used to perform cross-validation and evaluate models
from train_model import prepare_data # Import the function that prepares the dataset
from logistic_regression import create_logistic_regression_pipeline # Import Logistic Regression pipeline
from random_forest import create_random_forest_pipeline # Import Random Forest pipeline
from gradient_boosting import create_gradient_boosting_pipeline # Import Gradient Boosting pipeline


# Prepare the dataset using the function from train_model.py
# X_dev and y_dev will be used for cross-validation
# X_test and y_test remain reserved for final testing
X_dev, X_test, y_dev, y_test = prepare_data()


# Create 5-fold stratified cross-validation
# Divides the development dataset into 5 sections while keeping similar proportions of defaults and non-defaults
cv = StratifiedKFold(
    n_splits=5, # Use 5 folds for training and validation
    shuffle=True, # Shuffle applicants before dividing them into folds
    random_state=42 # Ensures the same folds are created each time
)


# Create the three machine learning pipelines
# Each model uses the same development features and preprocessing approach
models = {
    "Logistic Regression": create_logistic_regression_pipeline(X_dev),
    "Random Forest": create_random_forest_pipeline(X_dev),
    "Gradient Boosting": create_gradient_boosting_pipeline(X_dev)
}


# Define the performance metrics used to compare the models
scoring = {
    "accuracy": "accuracy", # Accuracy measures the proportion of correct predictions
    "precision": "precision", # Precision measures how many applicants predicted to default actually defaulted
    "recall": "recall", # Recall measures how many actual defaults the model correctly identified
    "f1": "f1",  # F1-score balances precision and recall
    "roc_auc": "roc_auc",  # ROC-AUC measures how well the model separates defaults from non-defaults across different thresholds
    "average_precision": "average_precision" # Average precision summarises precision and recall across different thresholds
}


# Create an empty list to store the results from each model
results = []


# Loops through each machine learning model
for model_name, pipeline in models.items():

    # Display which model is currently being evaluated
    print("\nEvaluating:", model_name)

    # Perform 5-fold stratified cross-validation
    # The pipeline is fitted separately on each training fold
    # Missing value medians, scaling and encoding are learned from training folds only
    scores = cross_validate(
        pipeline, # Model pipeline being evaluated
        X_dev, # Development applicant features
        y_dev, # Actual default outcomes for development applicants
        cv=cv, # Use the same 5-fold stratified cross-validation
        scoring=scoring, # Calculate the selected performance metrics
        n_jobs=1, # Avoid running multiple cross-validation folds at the same time
        error_score="raise" # Display errors instead of silently returning missing results
    )

    # Store the average performance across the five folds
    results.append({
        "Model": model_name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1-score": scores["test_f1"].mean(),
        "ROC-AUC": scores["test_roc_auc"].mean(),
        "Average Precision": scores["test_average_precision"].mean() # Summarises how well model identifies actual defaults across diff classification thresholds, using the precision–recall curve
    })


# Convert the results into a table
results_df = pd.DataFrame(results)


# Display results rounded to three decimal places
print("\nModel comparison results")
print(results_df.round(3).to_string(index=False))

#Results
#MODEL COMPARISON RESULTS
#              Model  Accuracy  Precision  Recall  F1-score  ROC-AUC  Average Precision
#Logistic Regression     0.808      0.681   0.470     0.556    0.825              0.653
#      Random Forest     0.812      0.731   0.417     0.530    0.833              0.660
#  Gradient Boosting     0.821      0.709   0.507     0.591    0.842              0.681