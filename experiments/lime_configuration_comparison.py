# Compare different LIME configurations across multiple applicants

# Import libraries for data handling, model loading and performance measurement
import numpy as np
import pandas as pd
import joblib
import time
import matplotlib.pyplot as plt

# Import existing LIME explanation function and development dataset
from lime_applicant_explanations import explain_lime_applicant, X_dev

# Load saved prediction model
saved_model = joblib.load("creditsense_model.joblib")

model_pipeline = saved_model["pipeline"]
threshold = saved_model["threshold"]

# Define LIME configurations for comparison
configurations = {
    "Baseline": {"kernel_width": None,"discretize_continuous": True},
    "Alternative A": {"kernel_width": 2.0, "discretize_continuous": True},
    "Alternative B": {"kernel_width": 1.0, "discretize_continuous": True},
    "Alternative C": { "kernel_width": None, "discretize_continuous": False}
}

# Keep other experimental parameters consistent
num_features = 10
num_samples = 5000

# Display configurations being investigated
print("\nLIME configuration comparison")
for name, settings in configurations.items():
    print(f"\n{name}")
    print(f"Kernel width: {settings['kernel_width']}")
    print(f"Discretisation: {settings['discretize_continuous']}")
    print(f"Number of features: {num_features}")
    print(f"Number of samples: {num_samples}")

# Calculate default probabilities for development applicants
development_probabilities = model_pipeline.predict_proba(X_dev)[:, 1]

# Store predicted probabilities alongside applicant indices
applicant_probabilities = pd.DataFrame({"Default probability": development_probabilities}, index=X_dev.index)

# Separate applicants according to their predicted default probability
lower_risk = applicant_probabilities[applicant_probabilities["Default probability"] < 0.25]
borderline_risk = applicant_probabilities[(applicant_probabilities["Default probability"] >= 0.25) & (applicant_probabilities["Default probability"] < 0.45)]
higher_risk = applicant_probabilities[applicant_probabilities["Default probability"] >= 0.45]

# Randomly select 10 applicants from each risk group
lower_sample = lower_risk.sample(n=10, random_state=42).copy()
borderline_sample = borderline_risk.sample(n=10, random_state=42).copy()
higher_sample = higher_risk.sample(n=10, random_state=42).copy()

# Identify risk group of each selected applicant
lower_sample["Risk group"] = "Lower risk"
borderline_sample["Risk group"] = "Borderline risk"
higher_sample["Risk group"] = "Higher risk"

# Combine selected applicants into one dataset
selected_applicants = pd.concat([lower_sample, borderline_sample, higher_sample])

# Display selected applicants for configuration testing
print("\nSelected applicants")
print(selected_applicants)
print("\nNumber of applicants:", len(selected_applicants))
print("\nRisk group distribution:")
print(selected_applicants["Risk group"].value_counts())

# Store individual configuration testing results
results = []

# Calculate the total number of explanations
total_experiments = len(configurations) * len(selected_applicants)

completed_experiments = 0

# Test each LIME configuration across the selected applicants
for configuration_name, settings in configurations.items():
    print(f"\nTesting configuration: {configuration_name}")
    for applicant_index, applicant_info in selected_applicants.iterrows():

        # Retrieve individual applicant information
        applicant = X_dev.loc[[applicant_index]]

        # Retrieve original model probability
        model_probability = applicant_info["Default probability"]

        # Record starting time
        start_time = time.perf_counter()

        # Generate individual LIME explanation
        explanation = explain_lime_applicant(
            model_pipeline=model_pipeline,
            applicant=applicant,
            kernel_width=settings["kernel_width"],
            discretize_continuous=settings["discretize_continuous"],
            num_features=num_features,
            num_samples=num_samples
        )

        # Calculate explanation processing time
        processing_time = time.perf_counter() - start_time

        # Extract LIME evaluation results
        fidelity = explanation.score
        lime_probability = explanation.predict_proba[1]
        local_prediction = float(np.asarray(explanation.local_pred).ravel()[0])

        # Calculate local approximation error
        approximation_error = abs(model_probability - local_prediction)

        # Verify prediction consistency
        prediction_consistency = np.isclose(
            model_probability,
            lime_probability
        )

        # Store individual experimental results
        results.append({
            "Configuration": configuration_name,
            "Applicant index": applicant_index,
            "Risk group": applicant_info["Risk group"],
            "Model probability": model_probability,
            "LIME input probability": lime_probability,
            "LIME local prediction": local_prediction,
            "Fidelity": fidelity,
            "Approximation error": approximation_error,
            "Prediction consistency": prediction_consistency,
            "Processing time": processing_time
        })

        # Display experimental progress
        completed_experiments += 1

        print(
            f"Completed {completed_experiments}/{total_experiments} | "
            f"Fidelity: {fidelity:.4f} | "
            f"Approximation error: {approximation_error:.4f} | "
            f"Time: {processing_time:.2f}s"
        )

# Convert experimental results into a DF
results_df = pd.DataFrame(results)

# Save individual experimental results
results_df.to_csv("results/lime_configuration_results.csv", index=False)

# Confirm experiment explanations completion
print("Total explanations generated:", len(results_df))

# Calculate summary statistics for each LIME configuration
summary_df = results_df.groupby("Configuration", sort=False).agg(
    Applicants=("Applicant index", "count"),
    Mean_Fidelity=("Fidelity", "mean"),
    Median_Fidelity=("Fidelity", "median"),
    Minimum_Fidelity=("Fidelity", "min"),
    Maximum_Fidelity=("Fidelity", "max"),
    Fidelity_Std=("Fidelity", "std"),
    Mean_Approximation_Error=("Approximation error", "mean"),
    Maximum_Approximation_Error=("Approximation error", "max"),
    Prediction_Consistency=("Prediction consistency", "mean"),
    Mean_Processing_Time=("Processing time", "mean")
).reset_index()

# Convert prediction consistency into a percentage
summary_df["Prediction_Consistency"] *= 100

# Display configuration comparison results
print("\nLIME configuration summary")
print(summary_df.round(4).to_string(index=False))

# Save configuration summary
summary_df.to_csv("results/lime_configuration_summary.csv", index=False)

# Compare LIME performance across different applicant risk groups
risk_group_summary = results_df.groupby(
    ["Configuration", "Risk group"],
    sort=False
).agg(
    Applicants=("Applicant index", "count"),
    Mean_Fidelity=("Fidelity", "mean"),
    Mean_Approximation_Error=("Approximation error", "mean"),
    Mean_Processing_Time=("Processing time", "mean")
).reset_index()

# Display performance across risk groups
print("\nLIME performance across risk groups")
print(risk_group_summary.round(4).to_string(index=False))

# Save risk group comparison results
risk_group_summary.to_csv("results/lime_risk_group_summary.csv", index=False)

# Compare mean fidelity across LIME configurations
plt.figure(figsize=(9, 5))

plt.bar(
    summary_df["Configuration"],
    summary_df["Mean_Fidelity"],
    color=["grey", "steelblue", "seagreen", "orange"]
)

plt.title("Mean LIME fidelity by configuration")
plt.xlabel("LIME configuration")
plt.ylabel("Mean fidelity (R²)")
plt.ylim(0, 1)

# Display values above each bar
for index, value in enumerate(summary_df["Mean_Fidelity"]):
    plt.text(index, value + 0.02, f"{value:.4f}", ha="center")

plt.tight_layout()
plt.savefig("visualisations/lime_fidelity_comparison.png", dpi=300)
plt.show()

# Compare mean approximation error across configurations
plt.figure(figsize=(9, 5))

plt.bar(
    summary_df["Configuration"],
    summary_df["Mean_Approximation_Error"],
    color=["grey", "steelblue", "seagreen", "orange"]
)

plt.title("Mean LIME Approximation Error by Configuration")
plt.xlabel("LIME Configuration")
plt.ylabel("Mean Absolute Approximation Error")
plt.ylim(0, 0.25)

# Display values above each bar
for index, value in enumerate(summary_df["Mean_Approximation_Error"]):
    plt.text(index, value + 0.005, f"{value:.4f}", ha="center")

plt.tight_layout()
plt.savefig("visualisations/lime_approximation_error_comparison.png", dpi=300)
plt.show()

# Restructure risk group results for visualisation
risk_error_plot = risk_group_summary.pivot(
    index="Risk group",
    columns="Configuration",
    values="Mean_Approximation_Error"
)

# Maintain logical risk group and configuration order
risk_error_plot = risk_error_plot.reindex(
    index=["Lower risk", "Borderline risk", "Higher risk"],
    columns=list(configurations.keys())
)

# Compare approximation error across risk groups
risk_error_plot.plot(
    kind="bar",
    figsize=(11, 6),
    color=["grey", "steelblue", "seagreen", "orange"]
)

plt.title("LIME approximation error across risk groups")
plt.xlabel("Applicant Risk Group")
plt.ylabel("Mean absolute approximation error")
plt.xticks(rotation=0)
plt.legend(title="Configuration")

plt.tight_layout()
plt.savefig("visualisations/lime_risk_group_comparison.png", dpi=300)
plt.show()

# Compare the distribution of individual fidelity scores
fidelity_distributions = [
    results_df.loc[
        results_df["Configuration"] == name,
        "Fidelity"
    ]
    for name in configurations
]

plt.figure(figsize=(9, 6))

plt.boxplot(
    fidelity_distributions,
    tick_labels=list(configurations.keys()),
    showmeans=True
)

plt.title("Distribution of LIME fidelity scores")
plt.xlabel("LIME Configuration")
plt.ylabel("Fidelity (R²)")
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("visualisations/lime_fidelity_distribution.png", dpi=300)
plt.show()