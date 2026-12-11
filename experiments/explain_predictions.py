# This file is to confirm that SHAP can explain trained gradient boosting model including its encoded categorical features
# Import the libraries needed for explainable AI
import pandas as pd # Import pandas so it displays explanation in a table
import shap
import numpy as np
from train_model import prepare_data # Import existing data preparation function
from gradient_boosting import create_gradient_boosting_pipeline # Import gradient boosting pipeline
import matplotlib.pyplot as plt # used ro disaply and sace SHAP visualtiasatiojns

# Prepare dataset using existing training file & will train using development data only
X_dev, X_test, y_dev, y_test = prepare_data()

# Create existing gradient boosting pipeline
model_pipeline = create_gradient_boosting_pipeline(X_dev)

# Train the pipeline using development dataset that handles missing values, encoding and scaling
model_pipeline.fit(X_dev, y_dev)

# Select the first applicant from the development dataset (not using the test dataset at this stage)
applicant = X_dev.iloc[[0]]

# Predict the probability that the applicant will default
default_probability = model_pipeline.predict_proba(applicant)[0, 1]

# Apply provisional classification threshold
threshold = 0.35

predicted_class = int(default_probability >= threshold)

print("\nApplicant prediction")
print(f"Default probability: {default_probability:.2%}") # Model estimates the probability the applicant will default within 24m
print(f"Classification threshold: {threshold:.2f}")  # Applicants with a threshold of >35% are classified as higher risk
print(f"Predicted class: {predicted_class}") # 0 = not to default and 1 default

if predicted_class == 1:
    print("Prediction: Higher risk of default")
else:
    print("Prediction: Lower risk of default")

# Access trained preprocessing and gradient boosting components
preprocessor = model_pipeline.named_steps["preprocessing"]
gradient_boosting_model = model_pipeline.named_steps["model"]

# Applying the same missing value handling and preprocessing used when training the model
applicant_clean = model_pipeline.named_steps["missing_values"].transform(applicant)
applicant_processed = preprocessor.transform(applicant_clean)

feature_names = preprocessor.get_feature_names_out() # Retrieve feature names after numerical scaling and categorical one hot encoding

explainer = shap.TreeExplainer(gradient_boosting_model) # Create a SHAP TreeExplainer for the trained gradient boosting model

# Calculate SHAP values for selected applicant
shap_values = explainer.shap_values(applicant_processed)
print("\nShap explanation")
print("Number of processed features:", len(feature_names))
print("SHAP values shape:", np.asarray(shap_values).shape)

# Create a table containing each processed feature and its SHAP value
# SHAP values show how individual features contribute to the models output
explanation_df = pd.DataFrame({
    "Feature": feature_names,  # Names of all processed features
    "SHAP Value": np.asarray(shap_values).flatten()   # np.asarray converts SHAP results into NumPy array & flatten() converts array into single dimensional list of values
})  # Allows each feature to be matched with its SHAP contibution

# Calculate the absolute SHAP value for each feature
# To identify the features with the greatest influence regardless of whether they increase or decrease predicted default risk
explanation_df["Absolute SHAP Value"] = ( # Colu,mn will stoer the size of each features conribution
    explanation_df["SHAP Value"].abs()) # Selecting the SHAP value coloumn & abs() removes - sign rom - valuess

# Sort the features by their absolute SHAP values
# The most influential features will appear first
explanation_df = explanation_df.sort_values( # Sort the DF using absolute SHAP value column
    by="Absolute SHAP Value", # Which column we want to sort
    ascending=False) # Sort from largest value to smallest

# Select the ten most influential features
top_features = explanation_df.head(10).copy() # Copy() creates separate copy so it can be modified independently

# Identify whether each feature increases or decreases default risk using column "Direction"
top_features["Direction"] = top_features["SHAP Value"].apply(  # apply() runs a function on every SHAP value in the column
    lambda value: "Increases default risk" # lambda creates a small function that examines each value
    if value > 0 # Positive SHAP values increase the models raw default score
    else "Decreases default risk"
    if value < 0 # Negative SHAP values decrease the models raw default score
    else "No contribution") # If 0 then feature does not contibute

# Display heading of the technical explanation so its easier to read terminal
print("\nTop 10 features infuencing this prediction")

print( # Prints technical SHAP explanation
    top_features[
        ["Feature", "SHAP Value", "Direction"] # Columns to display, feature shows name of processed feature, SHAP shows contibution to model & direction explains if positive or negative
    ].round(4).to_string(index=False)) # Rounds to 4 decimal places so its easier to read

# Save the technical explanation for assignment evidence
top_features.to_csv("results/applicant_shap_explanation.csv", index=False) # Prevents pandas from adding the DF row numbers

print("\nApplicant information") # Print heading applicants original information can be identifie

applicant_details = applicant.iloc[0] # Select the first row from our applicant DF - iloc[0] retrieves the applicants information as a pandas Series

# LoopS through every feature and its corresponding value
for feature_name, feature_value in applicant_details.items():  # items() allows access to both feature name and its value
    print(f"{feature_name}: {feature_value}") # Display the feature name and applicants actual value e.g annual_income_gbp: 35000

print("\nKey financial information") # Print heading for applicants financial information

annual_income = applicant_details["annual_income_gbp"] ## Retrieve applicant's annual income this value comes from the original development dataset

existing_debt = applicant_details["existing_debt_gbp"] # Jet applicants exiting debt

loan_amount = applicant_details["loan_amount_gbp"] # GEt applicants rewuested loan amount

# Retrieve the applicants monthly disposable income
monthly_disposable_income = applicant_details["monthly_disposable_income"]  # This is one of the financial features created earlier

debt_to_income_ratio = applicant_details["debt_to_income_ratio"]  # Retrieve applicants deb to income ratio -one of financial features created earlier

late_payments = applicant_details["num_late_payments_24m"] # Retrieve no. of late payments in the previous 24m

# Prints applicants annual income in pounds
print(f"Annual income: £{annual_income:,.2f}") # :, adds commas to make large numbers easier to read & :.2f displays two decimal places

print(f"Existing debt: £{existing_debt:,.2f}") # Prints applicants existing debt in pounds

print(f"Requested loan amount: £{loan_amount:,.2f}") # Prints requested loan amount in pounds

print(f"Estimated monthly disposable income: "f"£{monthly_disposable_income:,.2f}") # Prints the applicants estimated monthly disposable income

# Convert the debt to income ratio into a percentage
print(f"Debt to income ratio: {debt_to_income_ratio * 100:.2f}%") # Multiplying by 100 changes a decimal ratio into a percentage.

# PRints the number of late payments recorded in the previous 24m
print(f"Late payments in the last 24 months: {late_payments}")

# Prints heading to test a higher risk applicant
print("\nHigher risk test - applicant")

# Use our trained gradient boosting pipeline to predict default probabilities for all applications in the development dataset
# Not using the 900 test applications
development_probabilities = model_pipeline.predict_proba(X_dev)[:, 1]

# Find positions of applicants whose predicted default probability is equal to or greater than provisional threshold of 0.35
higher_risk_indices = np.where(development_probabilities >= threshold)[0] # np.where returns the positions that meet this condition

# Check whether the model identified any higher risk applicants
if len(higher_risk_indices) > 0: # len() counts how many applicants meet our threshold

    # Select the position of the first higher risk applicant
    higher_risk_index = higher_risk_indices[0] # [0] retrieves the first position from the matching applicants

    # Retrieve the selected applicants information
    higher_risk_applicant = X_dev.iloc[[higher_risk_index]] # iloc selects rows using their numerical position & double [[]] keep results as DF

    # Retrieve applicants predicted default probability
    higher_risk_probability = development_probabilities[higher_risk_index]# Use the probability already calculated by model
    print(f"Development row position: {higher_risk_index}") # Prints the selected applicants position in the dev dataset

    # PRint applicants predicted default probability
    print(f"Default probability: {higher_risk_probability:.2%}")  # :.2% converts decimal probability into a percentage
    print(f"Classification threshold: {threshold:.2f}") # Pritn classification threshold used by model

    # PRint the applicants predicted classification
    # The applicant meets or exceeds higher risk threshold
    print("Predicted class: 1")
    print("Prediction: Higher risk of default") # Explain what the predicted class means

else:
    print("No higher risk applicants were identified.") # Print message if no applicants meet threshold

# Check that at least one higher risk applicant is found
# Preventing errors if the model doesn't identify any applicants predicted default probability reaches threshold
if len(higher_risk_indices) > 0:
    print("\nHigher risk applicant SHAP explanation") # Prints heading to identify the SHAP explanation section

    # Retrieve the trained missing value handler from model pipeline
    missing_value_handler = model_pipeline.named_steps["missing_values"]  # This is the same handler used when training gradient boosting

    # Apply the trained missing value handler to the higher risk applicant
    higher_risk_clean = missing_value_handler.transform(higher_risk_applicant) # Missing values are replaced using statistics learned from dev dataset during model training

    # Apply trained preprocessor to cleaned applicant
    higher_risk_processed = preprocessor.transform(higher_risk_clean) # Performs same numerical scaling and categorical encoding applied when training the model

    # Calculate SHAP values for the higher risk applicant
    higher_risk_shap_values = explainer.shap_values(higher_risk_processed) # TreeExplainer examines how each processed feature contribute to gradient boosting models raw default score

    # Convert the SHAP values into a one dimensional numpy array
    higher_risk_shap_array = np.asarray(higher_risk_shap_values).flatten()  # flatten() allows us to match each value with its feature name

    # Create DF to store technical explanation
    # Each row represents one processed feature
    higher_risk_explanation = pd.DataFrame({
        "Feature": feature_names, # Store names of all 58 processed features
        "SHAP Value": higher_risk_shap_array # Store SHAP contribution for each processed feature
    })

    # Create column containing absolute SHAP values
    # Allows comparison of size of positive and negative contributions without considering their direction
    higher_risk_explanation["Absolute SHAP Value"] = (higher_risk_explanation["SHAP Value"].abs())

    # Sort the features from the largest absolute contribution to the smallest absolute contribution
    higher_risk_explanation = higher_risk_explanation.sort_values(by="Absolute SHAP Value", ascending=False)

    # Select 10 features with largest SHAP contributions
    higher_risk_top_features = (higher_risk_explanation.head(10).copy()) # copy() creates a separate DF for results

    # Create a column explaining direction of each contribution
    # Positive values push model towards higher default probability
    # Negative values push model towards lower default probability
    higher_risk_top_features["Direction"] = (
        higher_risk_top_features["SHAP Value"].apply(
            lambda value: # Examine each SHAP value individually
            "Increases default risk" if value > 0  # Label positive contributions as increasing default risk
            else "Decreases default risk" if value < 0 # Label negative contributions as decreasing default risk
            else "No contribution") # Label zero contributions as having no contribution
    )

    # Display 10 most influential processed features
    print(
        higher_risk_top_features[
            ["Feature", "SHAP Value", "Direction"]
        ].round(4).to_string(index=False) # to_string(index=False) removes DF row numbers
    )   # round(4) limits numerical values to 4 decimal places

    # Save higher risk applicants technical explanation
    # This CSV file can be used as evidence in assignment
    higher_risk_top_features.to_csv(
        "results/higher_risk_shap_explanation.csv",
        index=False
    )

# Check if model identified at least one higher risk applicant
if len(higher_risk_indices) > 0: # This prevents errors if no applicant meets our classification threshold
    print("\nHigher risk applicant information") # Prints heading to identify applicant information section

    # Select the higher risk applicants information
    # This converts the single row DF into pandas series.
    higher_risk_details = higher_risk_applicant.iloc[0] # iloc[0] retrieves the first row from selected applicant DF

    # Loops through every feature and corresponding value
    for feature_name, feature_value in higher_risk_details.items(): # items() allows retrieval of feature name and applicant value
        print(f"{feature_name}: {feature_value}") # Print feature name followed by the applicants actual value
    print("\nHigher risk applicant financial information") # Printing a heading for the applicants financial information
    annual_income_high = higher_risk_details["annual_income_gbp"] # Get applicants annual income from their information
    existing_debt_high = higher_risk_details["existing_debt_gbp"] # Get applicants existing debt
    loan_amount_high = higher_risk_details["loan_amount_gbp"] # Get applicants requested loan amount
    disposable_income_high = higher_risk_details["monthly_disposable_income"]  # GEt applicants estimated monthly disposable income one of the financial features created earlier
    debt_ratio_high = higher_risk_details["debt_to_income_ratio"] # Get applicants debt to income ratio
    loan_ratio_high = higher_risk_details["loan_to_income_ratio"] # Grt applicant's loan to income ratioo
    late_payments_high = higher_risk_details["num_late_payments_24m"] # GEt no. of late payments in the previous 24m
    loan_term_high = higher_risk_details["loan_term_months"] # Get applicants requested loan term in months
    print(f"Annual income: £{annual_income_high:,.2f}")  # Ge applicans annual income in pounds & :, adds commas and .2f round to 2 decimal places
    print(f"Existing debt: £{existing_debt_high:,.2f}") # Get applicants existing debt in pounds
    print(f"Requested loan amount: £{loan_amount_high:,.2f}") # Get applicants requested loan amount in pounds
    print( f"Estimated monthly disposable income: "f"£{disposable_income_high:,.2f}") # Get applicants estimated monthly disposable income
    print(f"Debt to income ratio: {debt_ratio_high * 100:.2f}%")  # Convert debt to income ratio from decimal to percentage (multiplying by 100 makes value easier to interpret)
    print(f"Loan to income ratio: {loan_ratio_high * 100:.2f}%") # Convert loan to income ratio into percentage
    print(f"Loan term: {loan_term_high} months") # Prinst applicants requested loan term in months
    print(f"Late payments in the last 24 months: {late_payments_high}") # PRints no. of late payments in the previous 24m

# Check if high risk applicant was found
if len(higher_risk_indices) > 0:  # Prevents code from running if no applicant meets threshold
    print("\nHigher risk applicant plain english explanation") # Print a heading to identify the plain en explanation
    print( # Print models estimated probability of default
        f"The model estimates a {higher_risk_probability:.2%} "  # :.2% converts the decimal probability into %
        f"probability of default within 24 months.")

    # Explain the applicants classification
    # The classification is based on provisional threshold of 35%
    print("This application has been classified as higher risk because its predicted probability exceeds the current assessment threshold.")
    print("\nFactors influencing this assessment:") # Print heading introducing factors influencing prediction

    # Check if monthly disposable income increased the models risk score
    disposable_income_shap = higher_risk_explanation.loc[
        higher_risk_explanation["Feature"]
        == "num__monthly_disposable_income",
        "SHAP Value"  # Retrieve its SHAP value from technical explanation table
    ].iloc[0]

    # Only describe disposable income as increasing risk if SHAP contribution is positive for applicant
    if disposable_income_shap > 0:
        print( # Explain the applicant estimated monthly financial position
            f"Your estimated monthly disposable income is "
            f"£{disposable_income_high:,.2f}. "  # Value calculated using income and reported expenses
            f"This contributed towards a higher predicted risk.")

    debt_ratio_shap = higher_risk_explanation.loc[ # Retrieve SHAP contribution for the debt to income ratio
        higher_risk_explanation["Feature"]
        == "num__debt_to_income_ratio",
        "SHAP Value"].iloc[0]

    if debt_ratio_shap > 0: # Check if the debt to income ratio increased risk score
        print( # Explain the applicants existing debt relative to annual income
            f"Your existing debt represents "
            f"{debt_ratio_high * 100:.2f}% of your annual income. "
            f"This contributed towards a higher predicted risk.")

    loan_term_shap = higher_risk_explanation.loc[ # Get SHAP contribution for requested loan term
        higher_risk_explanation["Feature"]
        == "num__loan_term_months",
        "SHAP Value" ].iloc[0]

    if loan_term_shap > 0: # Check if loan term increased the models risk score
        print( # Explain how requested repayment period influenced the prediction
            f"Your requested loan repayment period is "
            f"{loan_term_high} months. "
            f"This contributed towards a higher predicted risk.")

    print("\nThis assessment is based on patterns identified by the prediction model. It does not guarantee that you will default on your loan.") # Explain that prediction is an estimate rather than certainty
    print("The prediction should support further review rather than automatically determine whether a loan application is approved or declined.") # Explain that models prediction isn't final lending decision3

# SHAP summary plot - visualisation shows which features influence predictions across multiple applicants
summary_applicants = X_dev.sample(n=200, random_state=42) # Select 200 applicants from the development dataset (random_state=42 ensures the same applicants are selected each time)
summary_clean = model_pipeline.named_steps["missing_values"].transform(summary_applicants) # Apply same missing value handling used during model training
summary_processed = preprocessor.transform(summary_clean) # Apply trained preprocessing, including scaling and one hot encoding
summary_shap_values = explainer.shap_values(summary_processed) # Calculate SHAP values for the 200 selected applicants
shap.summary_plot(summary_shap_values, summary_processed, feature_names=feature_names, max_display=15, show=False) # Generate a SHAP summary plot showing 15 most influential features
plt.tight_layout() # Adjust layout so feature names are visible
plt.savefig("visualisations/shap_summary_plot.png", dpi=300, bbox_inches="tight") # Save visualisation for assignment
plt.show() # Display visualisation

# SHAP waterfall plots - they show how individual features contribute to an applicants prediction
base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0]) # Get models expected output before considerinhg applicant features

# Making waterfall plot for lower risk applicant
lower_risk_explanation = shap.Explanation(values=np.asarray(shap_values).flatten(), base_values=base_value, data=applicant_processed[0], feature_names=feature_names)
shap.plots.waterfall( lower_risk_explanation, max_display=10, show=False)
plt.gcf().set_size_inches(16, 8) # Increase size of generated plot
plt.savefig("visualisations/shap_waterfall_lower_risk.png", dpi=300, bbox_inches="tight") # Saving the image
plt.show() # Disalayong img

# Waterfall plot for higher risk applicant
if len(higher_risk_indices) > 0:
    higher_risk_waterfall = shap.Explanation(
        values=higher_risk_shap_array,
        base_values=base_value,
        data=higher_risk_processed[0],
        feature_names=feature_names)

    shap.plots.waterfall(
        higher_risk_waterfall,
        max_display=10,
        show=False)

    plt.gcf().set_size_inches(16, 8)
    plt.subplots_adjust(left=0.35)

    plt.savefig("visualisations/shap_waterfall_higher_risk.png", dpi=300, bbox_inches="tight") # Saving image
    plt.show() # Displaying image
