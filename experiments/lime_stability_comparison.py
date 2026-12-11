# Investigate LIME explanation stability across different random seeds

# Import libraries for data handling and model loading
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Import existing LIME explanation function and development dataset
from lime_applicant_explanations import explain_lime_applicant, X_dev

# Load existing trained prediction model
saved_model = joblib.load("creditsense_model.joblib")

model_pipeline = saved_model["pipeline"]
threshold = saved_model["threshold"]

# Define LIME configurations for stability testing
configurations = {
    "Baseline": {"kernel_width": None, "discretize_continuous": True},
    "Alternative A": {"kernel_width": 2.0, "discretize_continuous": True},
    "Alternative B": {"kernel_width": 1.0, "discretize_continuous": True},
    "Alternative C": {"kernel_width": None, "discretize_continuous": False}
}

# Define different random seeds for stability testing
random_seeds = [42, 100, 200, 300, 400]

# Maintain consistent experimental parameters
num_features = 10
num_samples = 5000

# Load results from previous configuration experiment
previous_results = pd.read_csv("results/lime_configuration_results.csv")

# Retrieve the same 30 applicants used in configuration testing
selected_applicants = previous_results[
    previous_results["Configuration"] == "Baseline"
][[
    "Applicant index",
    "Risk group",
    "Model probability"
]].copy()

# Display selected applicants
print("\nSelected applicants for stability testing")
print(selected_applicants.to_string(index=False))

# Display applicant distribution
print("\nRisk group distribution:")
print(selected_applicants["Risk group"].value_counts())

# Calculate the total number of explanations required
total_experiments = (
    len(configurations) *
    len(selected_applicants) *
    len(random_seeds)
)

print("\nNumber of configurations:", len(configurations))
print("Number of applicants:", len(selected_applicants))
print("Number of random seeds:", len(random_seeds))
print("Total explanations required:", total_experiments)

# Store individual explanation results and feature contributions
stability_results = []
feature_results = []

# Track experimental progress
completed_experiments = 0

# Test each configuration across applicants and random seeds
for configuration_name, settings in configurations.items():
    print(f"\nTesting configuration: {configuration_name}")

    for _, applicant_info in selected_applicants.iterrows():

        # Retrieve selected applicant
        applicant_index = int(applicant_info["Applicant index"])
        applicant = X_dev.loc[[applicant_index]]

        # Retrieve original model probability
        model_probability = model_pipeline.predict_proba(applicant)[0, 1]

        # Generate explanations using different random seeds
        for seed in random_seeds:

            explanation = explain_lime_applicant(
                model_pipeline=model_pipeline,
                applicant=applicant,
                kernel_width=settings["kernel_width"],
                discretize_continuous=settings["discretize_continuous"],
                num_features=num_features,
                num_samples=num_samples,
                random_state=seed
            )

            # Extract explanation evaluation metrics
            fidelity = explanation.score
            lime_probability = explanation.predict_proba[1]

            local_prediction = float( np.asarray(explanation.local_pred).ravel()[0])

            # Calculate individual approximation error
            approximation_error = abs(model_probability - local_prediction)

            # Verify prediction consistency
            prediction_consistency = np.isclose( model_probability,lime_probability)

            # Store individual explanation results
            stability_results.append({
                "Configuration": configuration_name,
                "Applicant index": applicant_index,
                "Risk group": applicant_info["Risk group"],
                "Random seed": seed,
                "Model probability": model_probability,
                "LIME input probability": lime_probability,
                "LIME local prediction": local_prediction,
                "Fidelity": fidelity,
                "Approximation error": approximation_error,
                "Prediction consistency": prediction_consistency
            })

            # Extract selected features and contribution weights
            for feature_index, weight in explanation.as_map()[1]:

                feature_results.append({
                    "Configuration": configuration_name,
                    "Applicant index": applicant_index,
                    "Risk group": applicant_info["Risk group"],
                    "Random seed": seed,
                    "Feature index": feature_index,
                    "Contribution": weight,
                    "Direction": np.sign(weight)
                })

            # Display experimental progress
            completed_experiments += 1

            print(
                f"Completed {completed_experiments}/{total_experiments} | "
                f"Seed: {seed} | "
                f"Fidelity: {fidelity:.4f} | "
                f"Error: {approximation_error:.4f}"
            )

# Convert experimental results into DFs
stability_df = pd.DataFrame(stability_results)
feature_df = pd.DataFrame(feature_results)

# Save individual explanation results
stability_df.to_csv("results/lime_stability_results.csv",index=False)

# Save individual feature contributions
feature_df.to_csv("results/lime_feature_stability_results.csv",index=False)

# Display experiment completion
print("\nLIME stability testing completed.")
print("Total explanations generated:", len(stability_df))
print("Total feature contributions recorded:", len(feature_df))

# Verify prediction consistency across all explanations
print("Prediction consistency:", 
    f"{stability_df['Prediction consistency'].mean() * 100:.2f}%")