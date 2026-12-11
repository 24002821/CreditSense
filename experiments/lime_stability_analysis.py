# This file summarises LIME performance and stability across different random seeds results will support 
# the selection of the final LIME configuration for CreditSense

# Import pandas for data handling and statistical analysis
import pandas as pd

# Load results generated during the previous LIME stability experiment avoiding generating 600 individual LIME explanations again
stability_df = pd.read_csv("results/lime_stability_results.csv")

# Calculate performance and stability metrics for each individual applicant
# Group results by configuration and applicant index to ensure that variation is measured across random seeds for the same applicant and configuration
applicant_summary = stability_df.groupby(
    ["Configuration", "Applicant index"],
    sort=False # Maintains original configuration order
).agg(
    # Calculate average fidelity across five random seeds
    Mean_Fidelity=("Fidelity", "mean"),

    # Measure how much fidelity varies when random seed changes
    # A lower standard deviation indicates more consistent fidelity
    Fidelity_Std=("Fidelity", "std"),

    # Calculate average difference between original model prediction and prediction produced by LIME's local approximation
    Mean_Approximation_Error=("Approximation error", "mean"),

    # Measure how much approximation error varies across random seeds
    # A lower standard deviation indicates more consistent approximation errors
    Approximation_Error_Std=("Approximation error", "std"),

    # Calculate proportion of explanations where LIME received the same prediction probability as original trained model
    Prediction_Consistency=("Prediction consistency", "mean")

).reset_index() # Converts grouped index values back into DF columns

# Summarise overall performance and stability for each LIME configuration
# Use individual applicant results to calculate configuration level averages
stability_summary = applicant_summary.groupby(
    "Configuration",
    sort=False # Retains Baseline, Alternative A, B and C order
).agg(
    # Count number of applicants evaluated for each configuration
    Applicants=("Applicant index", "count"),

    # Calculate overall average fidelity across all selected applicants
    # Higher fidelity indicates a better fit to model within sampled neighbourhood
    Mean_Fidelity=("Mean_Fidelity", "mean"),

    # Calculate average within applicant fidelity standard deviation
    # This measures how sensitive fidelity is to changes in random seeds
    Mean_Fidelity_Std=("Fidelity_Std", "mean"),

    # Calculate overall average approximation error across applicants
    # Lower approximation error indicates a closer approximation of original models individual prediction
    Mean_Approximation_Error=("Mean_Approximation_Error", "mean"),

    # Calculate average within applicant approximation error standard deviation
    # This measures how sensitive approximation accuracy is to random sampling
    Mean_Error_Std=("Approximation_Error_Std", "mean"),

    # Calculate overall prediction consistency across all applicants
    # This verifies whether LIME consistently received original model probability
    Prediction_Consistency=("Prediction_Consistency", "mean")
).reset_index()


# Convert prediction consistency from a proportion to percentage
stability_summary["Prediction_Consistency"] *= 100

# Display final stability comparison in terminal
print("\nFinal LIME stability summary")

# Round displayed numerical results to four decimal places for readability
# Remove the DF index from displayed results
print(stability_summary.round(4).to_string(index=False))

# Save the final stability summary for documentation and evaluation
# Retain the original numerical precision in the exported CSV file
stability_summary.to_csv(
    "results/lime_stability_summary.csv",
    index=False # Prevents an unnecessary index column from being exported
)