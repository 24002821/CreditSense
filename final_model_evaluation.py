# This file evaluates the final gradient boosting model using unseen test data
# The test data is only used for evaluation not for training or model selection

from train_model import prepare_data
from gradient_boosting import create_gradient_boosting_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix)

X_dev, X_test, y_dev, y_test = prepare_data() # Prepariing development and test datsetds

model_pipeline = create_gradient_boosting_pipeline(X_dev) # Creating selected gradient boosting midel

model_pipeline.fit(X_dev, y_dev) # Train model using the 5100 dev applicatioms only

test_probabilities = model_pipeline.predict_proba(X_test)[:, 1] # Predict default probabilieites for the 900 unseen test applications

threshold = 0.35 # Use threshold selected during cross validation

test_predictions = (test_probabilities >= threshold).astype(int) # Classifying each application as lower risk (0) or higher risk (1)

# Calculating final evaluation metrics
accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions)
recall = recall_score(y_test, test_predictions)
f1 = f1_score(y_test, test_predictions)
roc_auc = roc_auc_score(y_test, test_probabilities)
average_precision = average_precision_score(y_test, test_probabilities)

# Calculating confusion matrix
tn, fp, fn, tp = confusion_matrix(y_test, test_predictions, labels=[0, 1]).ravel()

# Display final evaluation results
print("\nFinal model evaluation")

print(f"\nModel: Gradient Boosting")
print(f"Classification threshold: {threshold}")
print(f"Test applications: {len(X_test)}")

print("\nPerformance metrics")
print(f"Accuracy: {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"F1-score: {f1:.3f}")
print(f"ROC-AUC: {roc_auc:.3f}")
print(f"Average Precision: {average_precision:.3f}")

print("\nConfusion matrix")
print(f"True Negatives: {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives: {tp}")

print("\nPrediction distribution")
print(f"Lower-risk applications: {(test_predictions == 0).sum()}")
print(f"Higher-risk applications: {(test_predictions == 1).sum()}")