# This file tests chosen applicants to ensure that explanations are given both the technical and plain english
from train_model import prepare_data # Import function that prepares development and test dataset & creates the three financial feature
from gradient_boosting import create_gradient_boosting_pipeline # Import function that creates gradient boosting pipeline
from applicant_explanations import explain_applicant, generate_plain_english_explanation # Reusable applicant explanation functtion & predicts default risk and calculates shap values


# Load prepared datasets
# X_dev contains 5,100 dev applications
# X_test contains 900 applications reserved for final testing
# y_dev and y_test contain corresponding target values
X_dev, X_test, y_dev, y_test = prepare_data()

# Create gradient boosting pipeline using dev features including missingvvalue handling, preprocessing and model
model_pipeline = create_gradient_boosting_pipeline(X_dev)

# Train model using only dev dataset
model_pipeline.fit(X_dev, y_dev)

# Select the first applicant from dev dataset
lower_risk_applicant = X_dev.iloc[[0]] # Double square brackets keep the result as a DF

# Call reusable explanation function for first applicant
# Function returns a dictionary containing prediction and SHAP results
lower_risk_result = explain_applicant(
    model_pipeline,
    lower_risk_applicant
)

# Print heading for first applicants prediction
print("\nLower risk applicant")

# Prints predicted probability as a percentage
print(
    f"Default probability: "
    f"{lower_risk_result['default_probability']:.2%}" # :.2% converts a decimal
)

# Print applicants risk classification
print(
    f"Classification: {lower_risk_result['classification']}"
)

# Print 10 most influential processed features
print(
    lower_risk_result["top_features"][
        ["Feature", "SHAP Value", "Direction"]
    ].round(4).to_string(index=False) # to_string(index=False) removes the DF row numbers
)

# Select applicant at development row position 5
# This was higher risk applicant identified in an earlier test
higher_risk_applicant = X_dev.iloc[[5]]

# Call the same reusable explanation function for the second applicant
higher_risk_result = explain_applicant(
    model_pipeline,
    higher_risk_applicant
)

# Print heading for the second applicants prediction
print("\nHigher risk applicant")

# Print  predicted default probability
print(
    f"Default probability: "
    f"{higher_risk_result['default_probability']:.2%}"
)

# Pritn applicants risk classification
print(
    f"Classification: {higher_risk_result['classification']}"
)

# Print 10 most influential processed features
print(
    higher_risk_result["top_features"][
        ["Feature", "SHAP Value", "Direction"]
    ].round(4).to_string(index=False)
)

# Make a plain en explanation for lower risk applicants
lower_risk_explanation = generate_plain_english_explanation(
    lower_risk_applicant,
    lower_risk_result
)

# Prints explanation
print("\nLower risk applicant - plain english information")
print(lower_risk_explanation)

# Make a plain en explanation for higher risk applicants
higher_risk_explanation = generate_plain_english_explanation(
    higher_risk_applicant,
    higher_risk_result
)

# Prints explanation
print("\nHigher rik applicant - plain english information")
print(higher_risk_explanation)