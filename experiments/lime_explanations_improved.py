# This file handles case to case scenarios using LIME explanations but with improvements like readable financial values and properly handled categorical features
# Import libraries needed for LIME and data handling & existing data preparation and model functions
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from train_model import prepare_data
from gradient_boosting import create_gradient_boosting_pipeline

X_dev, X_test, y_dev, y_test = prepare_data() # Prepare dev and test datasets

# Train gradient boosting pipeline using development data only
model_pipeline = create_gradient_boosting_pipeline(X_dev)
model_pipeline.fit(X_dev, y_dev)

# Use only original 21 predictive features for LIME
engineered_features = ["debt_to_income_ratio", "monthly_disposable_income", "loan_to_income_ratio"] # The three engineered financial features will be calcu;lated inside prediction functio

feature_names = [
    feature for feature in X_dev.columns
    if feature not in engineered_features]
lime_data = X_dev[feature_names].copy() # LIME access only 21 original predictive features

# Identify numerical and categorical features before one hot encoding
numerical_features = lime_data.select_dtypes(include="number").columns.tolist()
categorical_features = lime_data.select_dtypes(exclude="number").columns.tolist()

# Store category names so LIME can display readable labels
categorical_names = {}
categorical_indices = []

for feature in categorical_features:
    index = feature_names.index(feature) # Find position of this categorical feature
    categories = lime_data[feature].astype("category") # Convert categories into numerical codes for LIME
    categorical_names[index] = categories.cat.categories.tolist() # Store original category names
    lime_data[feature] = categories.cat.codes # Replace category values with their numerical codes
    categorical_indices.append(index) # Record which columns contain categorical data

# Fill missing numerical values using dev data medians for LIME
for feature in numerical_features: lime_data[feature] = lime_data[feature].fillna(lime_data[feature].median())

# Creating LIME explainer
lime_explainer = LimeTabularExplainer(
    training_data=lime_data.to_numpy(dtype=float),
    feature_names=feature_names,
    categorical_features=categorical_indices,
    categorical_names=categorical_names,
    class_names=["No default", "Default"],
    mode="classification",
    random_state=42)


# Convert LIMEs generated data back into the format for gradient boosting pipeline
def predict_for_lime(data):
    applicants = pd.DataFrame(data, columns=feature_names) # Create a DF using original feature names
    for index in categorical_indices: # Convert categorical codes back into original labels
        feature = feature_names[index]
        categories = categorical_names[index]
        codes = applicants[feature].round().astype(int)
        codes = codes.clip(0, len(categories) - 1) # Ensure codes stay within available categories
        applicants[feature] = [categories[code] for code in codes]

    # Recalculate engineered financial features so they remain consistent with financial information in each application
    applicants["debt_to_income_ratio"] = (applicants["existing_debt_gbp"] / applicants["annual_income_gbp"])
    applicants["monthly_disposable_income"] = (applicants["annual_income_gbp"] / 12 - applicants["monthly_expenses_gbp"])
    applicants["loan_to_income_ratio"] = (applicants["loan_amount_gbp"] / applicants["annual_income_gbp"])

    return model_pipeline.predict_proba(applicants) # Return models predicted probabilities

applicant = X_dev[feature_names].iloc[[0]].copy() # Select applicant using only original predictive features

lime_applicant = applicant.copy() # Convert its categorical values into LIMEs numerical codes

for index in categorical_indices:
    feature = feature_names[index]
    categories = categorical_names[index]
    lime_applicant[feature] = categories.index(applicant[feature].iloc[0])


# Replace any missing numerical values in selected applicant
for feature in numerical_features:
    lime_applicant[feature] = lime_applicant[feature].fillna(
        lime_data[feature].median())

probability = predict_for_lime(lime_applicant.to_numpy(dtype=float))[0,1] # Use same prediction function as LIME & recalculates the 3 engineered features befoer prediciton

print("\nImproved LIME explanation")
print(f"Predicted default probability: {probability:.2%}")

# Generate LIME explanation
explanation = lime_explainer.explain_instance(
    data_row=lime_applicant.iloc[0].to_numpy(dtype=float),
    predict_fn=predict_for_lime,
    num_features=10,
    labels=(1,))

# Display explanation in terminal
print("\nTop 10 LIME feature contributions:")

for feature, contribution in explanation.as_list(label=1):print(f"{feature}: {contribution:.4f}")

# Save explanation as an HTML file & PNG imhg
explanation.save_to_file("visualisations/lime_improved_lower_risk.html")
figure = explanation.as_pyplot_figure(label=1)
figure.savefig("visualisations/lime_improved_lower_risk.png", dpi=300, bbox_inches="tight")

# Selectibg same higher risk applicant used in SHAP
higher_risk_applicant = X_dev[feature_names].iloc[[5]].copy()

higher_risk_lime_applicant = higher_risk_applicant.copy() # Converting categorical values into LIME numerical codes

for index in categorical_indices:
    feature = feature_names[index]
    categories = categorical_names[index]

    higher_risk_lime_applicant[feature] = categories.index(
        higher_risk_applicant[feature].iloc[0])

for feature in numerical_features: # Filling missing numerical values using dev data medians
    higher_risk_lime_applicant[feature] = (
        higher_risk_lime_applicant[feature].fillna(
            lime_data[feature].median()))

higher_risk_probability = predict_for_lime(higher_risk_lime_applicant.to_numpy(dtype=float))[0, 1] # Calculate probability using all 24 model featuresb

print("\nImproved LIME explanation - Higher risk applicant")
print(f"Predicted default probability: {higher_risk_probability:.2%}")

# Generating explanation
higher_risk_explanation = lime_explainer.explain_instance(
    data_row=higher_risk_lime_applicant.iloc[0].to_numpy(dtype=float),
    predict_fn=predict_for_lime,
    num_features=10,
    labels=(1,))

print("\nTop 10 LIME feature contributions:") # Prints explanation in terminal
for feature, contribution in higher_risk_explanation.as_list(label=1):
    print(f"{feature}: {contribution:.4f}")

# Save HTML and PNG visualisations
higher_risk_explanation.save_to_file( "visualisations/lime_improved_higher_risk.html")
higher_risk_figure = higher_risk_explanation.as_pyplot_figure(label=1)
higher_risk_figure.savefig("visualisations/lime_improved_higher_risk.png", dpi=300, bbox_inches="tight")
