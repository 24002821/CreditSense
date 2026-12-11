# This file contains the explanations which will help understand choice made by model to both technical and non technical 

import numpy as np # Import numpy so can work with numerical arrays
import pandas as pd # Import pandas so SHAP values can be organised into a table
import shap # Import SHAP so individual model predictions can be explained
import matplotlib.pyplot as plt # Generate individual SHAP visualisations

# Defining a reusable function for explaining an applicants prediction
def explain_applicant(model_pipeline, applicant, threshold=0.35): # model_pipeline trained gradient boosting pipeline, applicant DF containing one applicants info

    # Check that the applicant DF contains exactly one row - designed to explain one applicant at a time
    if len(applicant) != 1:
        # Stop the function if more than one applicant was provided & prevents explanations from being merged together
        raise ValueError("Please provide ONE applicant only.")

    # Use trained model pipeline to predict default probabilities
    default_probability = model_pipeline.predict_proba(applicant)[0, 1]  # predict_proba  probabilities for classes 0 and 1 & [0, 1] get probability of class 1 for applicant
  
    # Compare the predicted probability with classification threshold
    predicted_class = int(default_probability >= threshold) # int() converts true in 1 and false to 0

    # Make readable classification based on predicted class
    classification = ("Higher risk of default" if predicted_class == 1 else "Lower risk of default") # Class 1 means high risk and class 0 means low risk

    # Get trained missing value handler from train model pipeline (uses the statistics learned during model training)
    missing_value_handler = model_pipeline.named_steps["missing_values"]

    # Apply trained missing value handler to the applicant 
    applicant_clean = missing_value_handler.transform( applicant ) # This replaces missing values without changing original data 

    # Get trained preprocessing component
    preprocessor = model_pipeline.named_steps["preprocessing"] # This handles numerical scaling and categorical encoding

    # Transform cleaned applicant using trained preprocessor (produces same feature format used during training)
    applicant_processed = preprocessor.transform(applicant_clean)

    # SHAP explains this model using processed applicant data
    gradient_boosting_model = model_pipeline.named_steps["model"] # Get trained gradient boosting model

    # Create a Treexplainer for trained gradient boosting model
    explainer = shap.TreeExplainer( gradient_boosting_model) # TreeExplainer explains predictions from tree models

    # Each value represents a features contribution to raw score
    shap_values = explainer.shap_values(applicant_processed) # Calculate SHAP contributions for selected applican

    # Get names of processed features incl. scaled numerical and encoded categorical features
    feature_names = preprocessor.get_feature_names_out()

    # This allows to match each feature with its contribution
    shap_array = np.asarray(shap_values).flatten() # Convert the SHAP results into a one dimensional numpy array

    # Create DFr containing tech explanation
    # Each row contains a processed feature and its SHAP value
    explanation_df = pd.DataFrame({
        "Feature": feature_names, # Store the processed feature name
        "SHAP Value": shap_array # Store corresponding SHAP contributions
    })

    # Calculate absolute value of each SHAP contribution
    explanation_df["Absolute SHAP Value"] = (explanation_df["SHAP Value"].abs())  # This identifies how strongly each feature influenced the result

    # Sort explanation by the largest absolute contribution
    explanation_df = explanation_df.sort_values(by="Absolute SHAP Value", ascending=False )# Most influential processed features will appear first

    # Create column describing direction of each contribution
    explanation_df["Direction"] = (
        explanation_df["SHAP Value"].apply(
            lambda value:  # Examine each SHAP value individually
            "Increases default risk" if value > 0 # Label positive values as increasing default risk
            else "Decreases default risk" if value < 0 # Label negative values as decreasing default risk
            else "No contribution" # Label 0 values as no contribution
        )
    )

    # Select 10 most influential processed features
    top_features = explanation_df.head(10).copy() # copy() creates a separate table containing these results

    # Return prediction and explanation results
    return {
        "default_probability": float(default_probability), # Return predicted probability as decimal
        "predicted_class": predicted_class, # Return predicted class as either 0 or 1
        "classification": classification,  # Return readable risk classification
        "top_features": top_features,  # Return 10 most influential processed features
        "all_features": explanation_df # Return all processed feature contributions
    }

# Define function that converts numerical values into pounds
def format_currency(amount):  # This ensures that negative amounts are displayed correctly
    if amount < 0: # Check if amount is negative
        return f"-£{abs(amount):,.2f}" # Convert amount into a positive number for formatting & display - sign before £ sign
    return f"£{amount:,.2f}" # Display positive amounts using normal £ sign

# Generate personalised plain en explanations
def generate_plain_english_explanation(applicant, result):
    if len(applicant) != 1: raise ValueError("Please provide exactly one applicant.") # Ensure only one applicant is being assessed

    applicant_details = applicant.iloc[0] # Get applicants original info

    # get predicted classification1 and complete SHAP explanation table
    classification = result["classification"]
    all_features = result["all_features"]

    explanation_lines = [] # Make empty list to store final explanarions

    # Display assessment outcome first without technical scores or probabilities
    explanation_lines.append("Assessment outcome\n")

    # Generate different text depending on the predicted classification
    if classification == "Higher risk of default":
        explanation_lines.append("Your loan application has been declined by MeridianCredit model. " \
        "This is a decision which the model has made based on information provided, if you believe the decision to be "
        "incorrect you can request a review by a lending specialist."
        )
    else:
        explanation_lines.append("Your application has been approved by MeridianCredit model as it was assessed as lower risk. " \
        "However, this does not guarantee that your loan application will be approved.")

    # Identify main contibuting features
    numerical_descriptions = { # Create readable descriptions for all numerical features
        "age_years": "your age",
        "num_dependents": "the number of people financially dependent on you",
        "months_in_current_job": "the length of time in your current job",
        "annual_income_gbp": "your reported annual income",
        "monthly_expenses_gbp": "your reported monthly expenses",
        "years_at_current_address": "the amount of time at your current address",
        "existing_debt_gbp": "the amount of debt you currently have",
        "num_existing_credit_lines": "the number of existing credit commitments",
        "num_late_payments_24m": "your recent payment history",
        "savings_balance_gbp": "the amount of savings you have",
        "loan_amount_gbp": "the amount you wish to borrow",
        "loan_term_months": "your requested repayment period",
        "debt_to_income_ratio": "your existing debt in relation to your income",
        "monthly_disposable_income": "the amount of money remaining after your reported monthly expenses",
        "loan_to_income_ratio": "the amount you wish to borrow in relation to your annual income"
    }

    categorical_descriptions = { # Create readable descriptions for all categorical features
        "region": "the area you live in",
        "employment_status": "your current employment circumstances",
        "credit_history": "your previous credit history",
        "has_savings_account": "whether you have a savings account",
        "checking_account_status": "the reported status of your current account",
        "loan_purpose": "your reason for requesting the loan",
        "has_guarantor": "whether you have someone guaranteeing your loan",
        "previous_application_declined": "your previous loan application history",
        "application_channel": "the method used to submit your application"
    }

    feature_contributions = {} # Create a dict to store contributions for original features

    # Loop through all processed features returned by SHAP
    for _, feature_row in all_features.iterrows():

        # Retrieve the processed feature name and its SHAP contribution
        feature_name = feature_row["Feature"]
        shap_value = feature_row["SHAP Value"]

        # Features matctched to their original names
        original_name = None

        if feature_name.startswith("num__"): original_name = feature_name.replace("num__", "", 1) # Identify numerical features by removing preprocessing prefix
        elif feature_name.startswith("cat__"): # Identify categorical features created through one hot encoding
            encoded_name = feature_name.replace("cat__", "", 1) # Remove categorical preprocessing prefix
            for categorical_name in categorical_descriptions: # Match encoded category to its original feature
                if encoded_name.startswith(categorical_name + "_"):
                    original_name = categorical_name
                    break
                
        if original_name is None: continue # Skip features that could not be identified

        # Combine contributions belonging to same original feature (preventing multiple cat being shown separated for same applicant)
        feature_contributions[original_name] = (feature_contributions.get(original_name, 0) + shap_value)

    # Removing features that made no meaningful contribution
    feature_contributions = {feature: value for feature, value in feature_contributions.items() if abs(value) > 0.000001}

    # Rank original features according to absolute SHAP contributions (strongest contibuttions in either direction)
    ranked_features = sorted(feature_contributions.items(), key=lambda item: abs(item[1]), reverse=True)

    # Select 3 most influential original features
    top_features = ranked_features[:3]

    explanation_lines.append("\nMain reasons for this assessment\n") # Add heading before displaying individual reasons

    # Generate conditional feature explanstions
    for feature_name, shap_value in top_features: # Loop through selected original features
        applicant_value = applicant_details[feature_name] # Get applicans original feature value

        # GEt general reafable description
        readable_name = numerical_descriptions.get(feature_name, categorical_descriptions.get(feature_name, feature_name))

        # Create general explanation for feature contribution (will be overwritten for specific features below)
        feature_explanation = f"The assessment considered {readable_name}."

        # Monthly disposable income
        if feature_name == "monthly_disposable_income":
            if applicant_value < 0: # If expenses go over estimatrd monthly income
                feature_explanation = ("Your reported monthly expenses exceed your estimated monthly income before tax.")

            elif applicant_value == 0: # No money lefy after reported expenses
                feature_explanation = ("Your reported income and expenses leave no remaining monthly income before tax.")

            else: # Money left after reported expenses
                feature_explanation = ("The assessment considered the amount of money remaining after your reported "
                "monthly expenses, before accounting for taxes or other unreported costs.")

        # Previous late payments
        elif feature_name == "num_late_payments_24m":
            if applicant_value == 0: # Applicant has no reported late payments
                feature_explanation = ("You reported no late payments within the previous 24 months.")

            elif applicant_value == 1: # Applicant has 1 reportet late payment
                feature_explanation = ("You reported a late payment within the previous 24 months.")

            else: # Applicant has multiple reported late payments
                feature_explanation = ("You reported multiple late payments within the previous 24 months.")

        # Existing debr
        elif feature_name == "existing_debt_gbp":
            if applicant_value == 0:
                feature_explanation = ("You reported having no existing debt.")

            else: # Any amount of deby
                feature_explanation = ("The assessment considered the amount of debt you currently have.")

        # Existing credit commitments
        elif feature_name == "num_existing_credit_lines":
            if applicant_value == 0:
                feature_explanation = ("You reported having no existing credit lines.")

            else: # Any amint of credit ;innes
                feature_explanation = ("The assessment considered your existing credit commitments.")

        # Employment status
        elif feature_name == "employment_status":
            employment_explanations = {
                "Permanent": "You reported being in permanent employment.",
                "Fixed-term": "You reported working under a fixed-term contract.",
                "Self-employed": "You reported being self-employed.",
                "Zero-hours": "You reported working under a zero hours contract.",
                "Unemployed": "You reported being currently unemployed.",
                "Retired": "You reported being retired."
            }

            feature_explanation = employment_explanations.get( applicant_value, feature_explanation)

        # Credit history
        elif feature_name == "credit_history":
            credit_explanations = {
                "No credits taken": "You reported having no previous credit commitments.",
                "All paid on time": "Your reported credit history shows payments made on time.",
                "Existing credits paid": "Your reported credit history shows existing credits as paid.",
                "Past delays": "Your reported credit history includes previous payment delays.",
                "Critical account": "Your reported credit history includes an account classified as critical."
            }

            feature_explanation = credit_explanations.get(applicant_value, feature_explanation)

        # Savings account
        elif feature_name == "has_savings_account":
            if applicant_value == "Yes":  
                feature_explanation = ("You reported having a savings account.")

            else: 
                feature_explanation = ("You reported not having a savings account.")

        # Current account status
        elif feature_name == "checking_account_status":
            account_explanations = {
                "No account": "You reported not having a current account.",
                "Overdrawn": "You reported that your current account is overdrawn.",
                "0 to 500 GBP": "You reported having a current account with a balance between 0 and 500 pounds.",
                "500 GBP or more": "You reported having a current account with a balance of at least 500 pounds or more."
            }

            feature_explanation = account_explanations.get(applicant_value,feature_explanation)

        # Loan guarantoor
        elif feature_name == "has_guarantor":
            if applicant_value == "Yes":
                feature_explanation = ("You reported having someone who would guarantee your loan.")

            else:
                feature_explanation = ("You reported not having someone to guarantee your loan.")

        # Previous declinesd application
        elif feature_name == "previous_application_declined":
            if applicant_value == "Yes":
                feature_explanation = ("You reported having a previous loan application declined.")

            else:
                feature_explanation = ("You reported no previously declined loan applications.")

        # Detemine the contrinution dierctionm 
        if shap_value > 0: # Using actual SHAP contribution istead of assuming applicant circumstances increase or decrease risk
            direction = (" This contributed towards a higher predicted risk.")

        else:
            direction = (" This contributed towards a lower predicted risk.")

        explanation_lines.append(feature_explanation + direction) # Add explanation and contribution directio

    # Make sure if situation where no contributing features remain
    if not top_features:
        explanation_lines.append("No meaningful individual contributing factors were identified.")

    # Next steps provided to applicant
    explanation_lines.append("\nWhat you could do next:\n")

    explanation_lines.append("Check that information provided in your " \
    "application is accurate and up to date.") # Encourage applicant to verify their information

    explanation_lines.append("Request a correction if any information used " # Explain that incorrect information can be corrected
    "in your assessment is incorrect.") 

    explanation_lines.append("Ask for your application to be reviewed " \
    "by a person who can consider your individual circumstances.")  # Te;l opportunity to request human review

    explanation_lines.append("Provide additional information that " \
    "may be relevant to your financial circumstances.") # Tell applicant to provide additional relevant information

    # Explain limitations fo assessment
    explanation_lines.append("\nThis assessment is an estimate and " \
    "does not determine whether you will default on your loan.") # Not presenting prediction as a certain future outcome

    explanation_lines.append("The assessment should support human " \
    "judgement and review rather than automatically determine lending decision.") # Reinforce that application supports rather than replacinh human judgement

    plain_english_explanation = "\n".join(explanation_lines) # Combine all explanation sentences into single block of text

    return plain_english_explanation # Return completed explanation to gradio application

# Generate a visual explanation of individual SHAP contributions
def generate_shap_graph(result):
    shap_data = result["top_features"].copy() # Extract 10 most influential features

    labels = ( # Improve feature names for display
        shap_data["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
        .str.replace("_", " ", regex=False)
        .str.capitalize()
    )

    values = shap_data["SHAP Value"] # Extract original SHAP values

    colours = ["red" if value > 0 else "green" if value < 0 else "grey" # Red represents increased risk and green represents reduced risk
        for value in values]

    # Create horizontal bar chart
    figure, ax = plt.subplots(figsize=(10, 6))
    ax.barh(labels, values, color=colours)

    ax.invert_yaxis() # Display most influential feature at the top

    ax.axvline(0, color="black", linewidth=0.8) # Add reference line separating positive and negative contributions

    # Add graph title and axis label
    ax.set_title("Individual SHAP Explanation")
    ax.set_xlabel("SHAP Feature Contribution (Log-odds)")

    figure.tight_layout() # Adjust graph layout

    plt.close(figure) # Prevent unnecessary accumulation of open figures

    return figure # Return graph for display within Gradio