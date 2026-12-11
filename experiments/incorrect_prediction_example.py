# This file is an example of the model making an incorrect prediction on a false positive (predicted to default but didn't)
# For the presesnetiation

import joblib
from train_model import prepare_data

# Load final saved model
saved_model = joblib.load("creditsense_model.joblib")

model_pipeline = saved_model["pipeline"]
threshold = saved_model["threshold"]

# Get dev and test datasets
X_dev, X_test, y_dev, y_test = prepare_data()

# Generate predictions using final model
test_probabilities = model_pipeline.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= threshold).astype(int)

# Combine applicant details with prediction results
results = X_test.copy()

results["Actual outcome"] = y_test.to_numpy()
results["Predicted outcome"] = test_predictions
results["Default probability"] = test_probabilities

# Identify false positive predictions
false_positives = results[
    (results["Actual outcome"] == 0) &
    (results["Predicted outcome"] == 1)
]

# Select first false positive applicant
applicant = false_positives.iloc[0]

# Display selected applicant
print("\nIncorrect prediction example")

print(f"Total false positives: {len(false_positives)}")
print(f"Applicant index: {applicant.name}")
print("\nApplicant details:")
print(applicant.to_string())

print("\nPrediction summary")
print(f"Default probability: {applicant['Default probability']:.2%}")
print(f"Classification threshold: {threshold:.2%}")
print("Actual outcome: No default")
print("Predicted outcome: Higher risk of default")
print("Error type: False positive")

