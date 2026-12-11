# This file contains the thresholds comparison between model pipelines
#  Import the libraries needed to compare classification thresholds
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Import the development data and existing model pipelines
from train_model import prepare_data
from logistic_regression import create_logistic_regression_pipeline
from random_forest import create_random_forest_pipeline
from gradient_boosting import create_gradient_boosting_pipeline

# Prepare the dataset using existing training file
# Only use the development data because the test data must remain untouched
X_dev, X_test, y_dev, y_test = prepare_data()

# Create the same five cross validation folds for every model
# Stratification maintains the original class distribution in each fold
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define the probability thresholds wanted to investigate
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]

# Create the three existing models without changing their settings
models = {
    "Logistic Regression": create_logistic_regression_pipeline(X_dev),
    "Random Forest": create_random_forest_pipeline(X_dev),
    "Gradient Boosting": create_gradient_boosting_pipeline(X_dev)
}

# Store the results so they can be compared afterwards
results = []

# Evaluate each model using cross validation
for model_name, model in models.items():

    print(f"\nEvaluating: {model_name}")

    # Generate predictions for each development application
    # Each prediction comes from a model that was trained without that applications validation fold
    predicted_probabilities = cross_val_predict(
        model,
        X_dev,
        y_dev,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    # Compare different probability thresholds
    for threshold in thresholds:

        # Predict default when the probability meets or exceeds the threshold
        predictions = (predicted_probabilities >= threshold).astype(int)

        # Calculate the confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_dev, predictions).ravel()

        # Calculate the evaluation metrics
        accuracy = accuracy_score(y_dev, predictions)  # Accuracy measures the proportion of correct predictions
        precision = precision_score(y_dev, predictions, zero_division=0) # Precision measures how many applicants predicted to default actually defaulted
        recall = recall_score(y_dev, predictions, zero_division=0) # Recall measures how many actual defaults the model correctly identified
        f1 = f1_score(y_dev, predictions, zero_division=0) # F1 score balances precision and recall

        # Save the results for this model and threshold
        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "False Positives": fp, # Model predicts that an applicant will default, but they would actually repay their loan
            "False Negatives": fn  # Model predicts that an applicant will not default, but they actually do
        })


# Convert the results into a table
results_df = pd.DataFrame(results)

# Display the results to three decimal places
print("\nClassification threshold comparison")
print(results_df.round(3).to_string(index=False))

# Save the results in a separate file so they can be used in the assignment report
results_df.to_csv("results/threshold_comparison_results.csv", index=False)

# Extract threshold results for selected gradient boosting model
gb_results = results_df[results_df["Model"] == "Gradient Boosting"]

# Create a line plot to compare performance across different thresholds
plt.figure(figsize=(10, 6))

# Plot  evaluation metrics
plt.plot(gb_results["Threshold"], gb_results["Accuracy"], marker="o", label="Accuracy")

plt.plot(gb_results["Threshold"], gb_results["Precision"], marker="o", label="Precision")

plt.plot(gb_results["Threshold"], gb_results["Recall"], marker="o", label="Recall")

plt.plot(gb_results["Threshold"], gb_results["F1-score"], marker="o", label="F1-score")

# Highlight selected classification threshold
plt.axvline(x=0.35, color="black", linestyle="--", label="Selected threshold (0.35)")

# Add labels and title
plt.xlabel("Classification Threshold")
plt.ylabel("Performance Score")
plt.title("Gradient Boosting - Classification Threshold Performance")

# Display thresholds investigated
plt.xticks(thresholds)

# Add a legend and grid to improve readability
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Save graph for the assignment report
plt.savefig("visualisations/threshold_performance.png", dpi=300)

# Display graph
plt.show()