import pandas as pd
import matplotlib.pyplot as plt

# Store results from  fairness analysis
data = {
    # Demographic groups investigated
    "Group": [
        "Female", "Male",
        "Divorced", "Married", "Single", "Widowed",
        "Settled Status", "UK Citizen", "Visa Holder",
        "Living with family", "Mortgage", "Owner", "Renting"
    ],

    # False positive rates for each demographic group
    "FPR": [
        15.80, 11.69,
        9.33, 14.59, 14.68, 5.26,
        15.27, 13.26, 14.96,
        11.05, 5.86, 3.04, 24.13
    ],

    # False negative rates for each demographic group
    "FNR": [
        34.07, 35.99,
        36.57, 33.33, 36.77, 50.00,
        36.31, 34.02, 41.53,
        46.58, 66.67, 66.67, 23.35
    ]
}

# Convert fairness results into a DF
df = pd.DataFrame(data)

# Create a horizontal bar chart to compare FPR and FNR
# Use demographic groups as the labels
ax = df.set_index("Group").plot(
    kind="barh",
    figsize=(11, 8),
    width=0.75
)

# Set graph title and axis labels
plt.title("Fairness Analysis Across Demographic Groups")
plt.xlabel("Error Rate (%)")
plt.ylabel("Demographic Group")

# Set horizontal axis range for easier comparison
plt.xlim(0, 80)

# Add a legend to distinguish between FPR and FNR
plt.legend([
    "False Positive Rate",
    "False Negative Rate"
])

# Add horizontal lines to separate the four demographic categories
# Sex, marital status, residency status and housing status
for position in [1.5, 5.5, 8.5]:
    ax.axhline(position, linestyle="--", alpha=0.5)

# Display the exact percentage value next to each bar
for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f%%",
        padding=3,
        fontsize=9
    )

# Reverse the vertical axis to maintain the original group order
ax.invert_yaxis()

# Adjust the layout to prevent labels from being cut off
plt.tight_layout()

# Save the graph as a high-resolution image for the report
plt.savefig(
    "visualisations/fairness_demographic_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

# Display graph
plt.show()