# Checking if demographic information can be retreieved and matched correctly  & investigate if model makes different outcomes or more errors towards specific groups
import pandas as pd # So dataset can be read and worked with
import numpy as np  # fOr working with predicttion arrays 
from train_model import prepare_data # Function to prepare dev and test datsets
from sklearn.model_selection import StratifiedKFold, cross_val_predict # Cross validation tools 
from gradient_boosting import create_gradient_boosting_pipeline # gradient boosting pipeline
from sklearn.metrics import confusion_matrix # To calculate prediction errors

original_data = pd.read_csv("creditsense_applications.csv")  # Load original credit sense dataset, incl. demographic attributes excluded from model training

# Prepare the development and test datasets only using development data during this stage
X_dev, X_test, y_dev, y_test = prepare_data()

# Selecting demographic attributes to be investigated - previously excluded from predictive features
demographic_columns = [
    "sex",
    "marital_status",
    "residency_status",
    "housing_status"
]

# Get demographic info for development applicants
development_demographics = original_data.loc[ # Using .loc ensures selection of corresponding applicants
    X_dev.index, # X_dev.index contains original dataset row indices
    demographic_columns
].copy()

# Print no. of development applicants
print("\nFariness analysis - data preparation")
print(f"Development applicants: {len(X_dev)}")

# Print demographic attributes being investigated
print("\nDemographic attributes:")
print(development_demographics.columns.tolist())

# Print first five rows of demographic info
print("\nFirst five development applicants:")
print(development_demographics.head())


# Check if demographic info matches dev dataset
print("\nData alignment check:")
print(
    "Matching number of applicants:",  # Both datasets should have the same no. of applicants
    len(development_demographics) == len(X_dev)
)

# Check if both datasets have identical row indices in the same order
print(
    "Matching applicant indices:",
    development_demographics.index.equals(X_dev.index)
)

# Display no. of applicants in each demographic group which helps identify groups that may have too few applicants for reliable fairness comparisons
for column in demographic_columns:
    print(f"\n{column.upper()}") # Print name of demographic attribute
    print(development_demographics[column].value_counts(dropna=False)) # Print no. of applicants in each group

# Print heading for the cross validated predictions
print("\nFairness analysis for cross validated predictions")

# Creating the gradient boosting pipeline
model_pipeline = create_gradient_boosting_pipeline(X_dev)  # Incl. missing value handling, preprocessing and model


# Defining five fold stratified cross validation
cv = StratifiedKFold(  # Stratification keeps proportion of defaults similar across folds
    n_splits=5, # No. of splits 
    shuffle=True, # shuffle=True randomises order before creating folds
    random_state=42 # random_state=42 ensures  same folds are used each time
)

# Generating out of fold predicted probabilities where each applicant is predicted by a model that did not train on them
cv_probabilities = cross_val_predict(
    model_pipeline,
    X_dev,
    y_dev,
    cv=cv,
    method="predict_proba", # method="predict_proba" returns probabilities for both target classes
    n_jobs=-1
)[:, 1]

# Set the selected classification threshold
threshold = 0.35 # Applicants with probabilities >=35% are classified as higher risk

# Convert predicted probabilities into classes
cv_predictions = (cv_probabilities >= threshold).astype(int) # Class 1 = higher class 0 = lower predicted default risk

# Print no. of predictions generated
print(f"Out-of-fold predictions generated: {len(cv_predictions)}")

# Prints no. of applicants classified as higher risk
print(f"Higher-risk predictions: {np.sum(cv_predictions == 1)}")

# Prints no. of applicants classified as as lower risk
print(f"Lower-risk predictions: {np.sum(cv_predictions == 0)}")

# PRints % of applicants classified as higher risk
print(f"Higher-risk prediction rate: {np.mean(cv_predictions == 1):.2%}")

# Check that every development applicant has a prediction
print("Prediction count matches development data:" ,len(cv_predictions) == len(X_dev))

# Create a DF containing actual outcomes and predictions
fairness_data = pd.DataFrame({
    "Actual": y_dev,
    "Predicted": cv_predictions
}, index=X_dev.index) # Using X_dev.index keeps results aligned with correct applicants

# Adding demographic info. to prediction results
fairness_data = fairness_data.join(development_demographics) # Matching indices ensure each applicant receives the correct info.


# Defining a reusable function to calculate fairness metrics for each group
def calculate_fairness_metrics(data, demographic_column):
    results = [] # Creating an empty list to store results
    for group_name, group_data in data.groupby(demographic_column): # Grouping applicants by selected demographic attribute

        # GEt the actual default outcomes and predicted classifications
        actual = group_data["Actual"]
        predicted = group_data["Predicted"]

        # Calculating confusion matrix
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel() # labels=[0, 1] ensures both classes are included & ravel() converts from 2 dimesional to 1 dimensional array

        # Calculating % of applicants which defaulted
        actual_default_rate = actual.mean()

        # Calculatign % classified as higher risk
        higher_risk_rate = predicted.mean()

        # Calculating false positive rate
        fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan") # Measures incorrect higher risk classifications among non-defaulters

        # Calculating false negative rate
        fnr = fn / (fn + tp) if (fn + tp) > 0 else float("nan") # Measures missed defaults among actual defaulters

        # Storinh results for this demographic group
        results.append({
            "Group": group_name,
            "Applicants": len(group_data),
            "Actual Default Rate": actual_default_rate,
            "Higher-Risk Rate": higher_risk_rate,
            "False Positive Rate": fpr,
            "False Negative Rate": fnr
        })
    # Convert the results into a DF
    return pd.DataFrame(results)


# Printing heading for fairness results
print("\nFairness analysis for demographic group comparison")

# Calculating fairness metrics for each demographic attribute
for column in demographic_columns:
    fairness_results = calculate_fairness_metrics(fairness_data, column) # Run fairness calculation for selected attribute

    # Converting rates into percentages for easier interpretation rounding to 2 decimal placeas
    percentage_columns = ["Actual Default Rate", "Higher-Risk Rate", "False Positive Rate", "False Negative Rate"] 
    fairness_results[percentage_columns] = (fairness_results[percentage_columns] * 100).round(2)

    print(f"\n{column.upper()}") # Printing demographic attribute beinh investhated
    print(fairness_results.to_string(index=False)) # Printinh fairness metrics withouy DF row numbers

    # Calculate diff between highest and lowest false positive rates
    fpr_gap = (fairness_results["False Positive Rate"].max()- fairness_results["False Positive Rate"].min())

    # Calculating diff between highest and lowest false negative rates
    fnr_gap = (fairness_results["False Negative Rate"].max()- fairness_results["False Negative Rate"].min())

    # Prints fairness gaps in % pointa
    print(f"\nFalse Positive Rate Gap: {fpr_gap:.2f} percentage points")
    print(f"False Negative Rate Gap: {fnr_gap:.2f} percentage points")