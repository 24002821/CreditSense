# Test individual LIME explanations using the saved prediction model

import joblib
import numpy as np
from train_model import prepare_data
from lime_applicant_explanations import (explain_lime_applicant, generate_lime_graph)

# Load saved prediction model
saved_model = joblib.load("creditsense_model.joblib")
model_pipeline = saved_model["pipeline"]
threshold = saved_model["threshold"]

# Prepare development data
X_dev, _, _, _ = prepare_data()

# Select the same lower and higher risk applicants used previously
test_applicants = {
    "Lower risk applicant": X_dev.iloc[[0]],
    "Higher risk applicant": X_dev.iloc[[5]]}

# Test individual LIME explanations
for name, applicant in test_applicants.items():

    # Generate prediction using the saved model
    probability = model_pipeline.predict_proba(applicant)[0, 1]

    classification = (
        "Higher risk of default"
        if probability >= threshold
        else "Lower risk of default"
    )

    print(f"\nGenerating LIME explanation for {name}...", flush=True)
    # Generate individual LIME explanation
    explanation = explain_lime_applicant(model_pipeline, applicant)

    # Extract probability received by LIME
    lime_probability = explanation.predict_proba[1]

    # Display prediction results
    print(f"\n{name}")
    print("-" * 50)
    print(f"Model probability: {probability:.2%}")
    print(f"LIME probability: {lime_probability:.2%}")
    print(f"Classification: {classification}")

    # Check whether both probabilities match
    assert np.isclose(probability, lime_probability), ( "LIME probability does not match model probability")

    print("Probability consistency test: passed")

    # Display LIME feature contributions
    print("\nTop 10 LIME feature contributions:")

    for feature, contribution in explanation.as_list(label=1):
        print(f"{feature}: {contribution:.4f}")

    # Display local explanation fidelity
    print(f"\nLIME local fidelity (R²): {explanation.score:.4f}")

    # Generate and save individual LIME graph
    figure = generate_lime_graph(explanation)

    filename = "visualisations/" + name.lower().replace(" ", "_") + "_lime_test.png"
    figure.savefig(filename, dpi=300, bbox_inches="tight")

    print(f"Graph saved: {filename}")

print("\nAll LIME applicant tests passed successfully!")