# This file containts the running gradio application for CreditSense
from pathlib import Path
import joblib # Import joblib to load saved prediction model
import pandas as pd # To convert applicant inputs into a DF
import numpy as np # To represent missing numerical values
from applicant_explanations import (explain_applicant, generate_plain_english_explanation, generate_shap_graph) # Functions for individual applicant explanations
from lime_applicant_explanations import (explain_lime_applicant, generate_lime_graph) # Import functions for individual LIME explanations and visualisation
import gradio as gr # To create the user interface

model_data = joblib.load(Path(__file__).with_name("creditsense_model.joblib")) # Load trained CreditSense model 

# Get the model, classification threshold and feature names
model_pipeline = model_data["pipeline"]
threshold = model_data["threshold"]
features = model_data["features"]

# Prediction function to process applicant info
def predict_applicant(age_years, num_dependents, years_at_current_address, region, employment_status, months_in_current_job, annual_income_gbp,
    monthly_expenses_gbp, existing_debt_gbp, num_existing_credit_lines, has_savings_account, savings_balance_gbp, num_late_payments_24m, credit_history, 
    checking_account_status,  previous_application_declined, loan_amount_gbp, loan_term_months, loan_purpose, has_guarantor, application_channel):

    # Check all required fields have been completed
    required_fields = {"Applicant age": age_years, "Number of dependents": num_dependents, "Region": region, "Employment status": employment_status,
        "Months in current employment": months_in_current_job, "Annual income": annual_income_gbp, "Monthly expenses": monthly_expenses_gbp, "Existing debt": existing_debt_gbp,
        "Number of existing credit lines": num_existing_credit_lines, "Savings account status": has_savings_account, "Number of late payments": num_late_payments_24m,
        "Credit history": credit_history, "Checking account status": checking_account_status, "Previous application declined": previous_application_declined, "Loan amount": loan_amount_gbp,
        "Loan term": loan_term_months, "Loan purpose": loan_purpose, "Guarantor status": has_guarantor, "Application channel": application_channel}

    for field, value in required_fields.items():
        if value is None or value == "": raise gr.Error(f"Please complete the following field: {field}")

    # Validate numerical and financial information
    if age_years < 18: 
        raise gr.Error("The applicant must be at least 18 years old.")

    if annual_income_gbp <= 0: raise gr.Error("Annual income must be greater than zero.")

    if loan_amount_gbp <= 0: raise gr.Error("Loan amount must be greater than zero.")

    non_negative_fields = {"Number of dependents": num_dependents, "Months in current employment": months_in_current_job, "Monthly expenses": monthly_expenses_gbp,
        "Existing debt": existing_debt_gbp, "Number of existing credit lines": num_existing_credit_lines, "Number of late payments": num_late_payments_24m,
        "Years at current address": years_at_current_address, "Savings balance": savings_balance_gbp}

    for field, value in non_negative_fields.items():
        if value is not None and value < 0: raise gr.Error(f"{field} cannot be negative.")

    # Ensure address duration does not exceed applicant age
    if years_at_current_address is not None:
        if years_at_current_address > age_years:
            raise gr.Error("Years at current address cannot exceed age.")
    if years_at_current_address is None: years_at_current_address = np.nan # Handle missing address info

    if has_savings_account == "No": # Handle savings account information
        if savings_balance_gbp not in [None, 0]: raise gr.Error("Savings balance must be zero if the applicant has no savings account.")
        savings_balance_gbp = 0

    elif savings_balance_gbp is None: savings_balance_gbp = np.nan

    # Validate employment info
    if employment_status == "Unemployed" and months_in_current_job != 0: raise gr.Error("Months in current employment must be 0 for unemployed applicants.")
    
    # Store applicant info in a dictionary
    applicant = {"age_years": age_years, "num_dependents": num_dependents, "years_at_current_address": years_at_current_address, "region": region, "employment_status": employment_status,
        "months_in_current_job": months_in_current_job, "annual_income_gbp": annual_income_gbp, "monthly_expenses_gbp": monthly_expenses_gbp, "existing_debt_gbp": existing_debt_gbp,
        "num_existing_credit_lines": num_existing_credit_lines, "has_savings_account": has_savings_account, "savings_balance_gbp": savings_balance_gbp, 
        "num_late_payments_24m": num_late_payments_24m, "credit_history": credit_history, "checking_account_status": checking_account_status,
        "previous_application_declined": previous_application_declined, "loan_amount_gbp": loan_amount_gbp, 
        "loan_term_months": loan_term_months, "loan_purpose": loan_purpose, "has_guarantor": has_guarantor, "application_channel": application_channel}

    # Convert applicant info into a DF
    applicant_df = pd.DataFrame([applicant])

    # Calculate engineered features
    applicant_df["debt_to_income_ratio"] = (applicant_df["existing_debt_gbp"] / applicant_df["annual_income_gbp"])
    applicant_df["monthly_disposable_income"] = (applicant_df["annual_income_gbp"] / 12 - applicant_df["monthly_expenses_gbp"])
    applicant_df["loan_to_income_ratio"] = ( applicant_df["loan_amount_gbp"] / applicant_df["annual_income_gbp"])
    applicant_df = applicant_df[features] # Arrange features in same order used during model training

    # Generate prediction and individual SHAP explanations
    result = explain_applicant(model_pipeline, applicant_df, threshold)
    shap_graph = generate_shap_graph(result) # Generate individual SHAP graph

    default_probability = f"{result['default_probability'] * 100:.2f}%" # Extract prediction results

    classification = result["classification"]

    shap_explanation = result["top_features"].copy() # Get 10 most influential features & copy SHAP results for display
    shap_explanation["SHAP Value"] = shap_explanation["SHAP Value"].round(3) # Round values to 3 decimal places
    shap_explanation["Absolute SHAP Value"] = shap_explanation["Absolute SHAP Value"].round(3)
    shap_explanation["Feature"] = (shap_explanation["Feature"] # Improve feature names for display
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
        .str.replace("_", " ", regex=False)
        .str.capitalize()
    )

    plain_english_explanation = generate_plain_english_explanation(applicant_df, result) # Generate explanation for non technical users

    # Generate individual LIME explanation
    lime_explanation = explain_lime_applicant(model_pipeline, applicant_df)

    # Generate individual LIME graph
    lime_graph = generate_lime_graph(lime_explanation)

    # Extract LIME local fidelity score
    lime_fidelity = f"{lime_explanation.score:.4f}"

    return default_probability, classification, shap_explanation, plain_english_explanation, shap_graph, lime_graph, lime_fidelity # Return prediction and both explanations


# Creating CreditSense application
with gr.Blocks(title="CreditSense") as app:
    gr.Markdown("# CreditSense – Loan Default Prediction")  # gr.Markdown()	creates heading for section
    gr.Markdown("This application estimates the probability of a loan applicant defaulting within 24 months.")
    gr.Markdown("**Disclaimer**: This is a prototype. Predictions should support human judgement and should **NOT** be used to make automatic lending decisions.")
    gr.Markdown("**Instructions:** Please complete all required fields before submitting an assessment. Check any pre-filled numerical values. Years at current address"
    " and savings balance may be left empty if the information is unavailable.")

    gr.Markdown("## 1. Applicant Information") # Applicant information
    with gr.Row(): # gr.Row() displays the input fields alongside each other
        age_years = gr.Number(label="Applicant age", minimum=18, precision=0, value= None) # gr.Number()	allows user to enter numerical values
        num_dependents = gr.Number(label="Number of dependents", minimum=0, precision=0, value=None) # label provides readable name for input field 
        years_at_current_address = gr.Number(label="Years at current address", minimum=0, value=None) # minimum	restricts minimum permitted value
        region = gr.Dropdown(choices=["London", "Midlands", "North East", "North West", "Northern Ireland", 
            "Scotland", "South East", "South West", "Wales", "Yorkshire"], label="Region of residence", value=None)

    gr.Markdown("## 2. Employment and Income") # Employment and income information
    with gr.Row():         # gr.Dropdown restricts users to employment categories recogniosed by trained model
        employment_status = gr.Dropdown(choices=["Permanent", "Fixed-term", "Self-employed", "Zero-hours", "Unemployed", "Retired"], label="Employment Status", value=None)
        months_in_current_job = gr.Number( label="Months in current employment", minimum=0, precision=0, value=None) # precision=0 restricts value to whole numbers

    with gr.Row():
        annual_income_gbp = gr.Number(label="Gross annual income (£)", minimum=1, value=None)
        monthly_expenses_gbp = gr.Number(label="Monthly expenses (£)", minimum=0, value=None)

    gr.Markdown("## 3. Financial Circumstances") # Existing debt ot credit
    with gr.Row():
        existing_debt_gbp = gr.Number(label="Existing debt (£)", minimum=0, value=None)
        num_existing_credit_lines = gr.Number( label="Number of existing credit lines", minimum=0, precision=0, value=None)

    with gr.Row():          # gr.Radio displays both available options directly 
        has_savings_account = gr.Radio( choices=["Yes", "No"], label="Does the applicant have a savings account?")
        savings_balance_gbp = gr.Number(label="Savings Balance (£)", minimum=0, value=None)

    gr.Markdown("## 4. Credit History and Banking") # Credit history and banking info
    with gr.Row():
        num_late_payments_24m = gr.Number(label="Number of late payments in the last 24 months", minimum=0, precision=0, value=None)
        credit_history = gr.Dropdown(
            choices=["No credits taken", "All paid on time", "Existing credits paid", "Past delays", "Critical account"], label="Credit History", value=None)

    with gr.Row():
        checking_account_status = gr.Dropdown(
            choices=[ "No account", "Overdrawn", "0 to 500 GBP", "500 GBP or more"], label="Checking Account Status", value=None)
        previous_application_declined = gr.Radio(choices=["Yes", "No"], label="Has a previous loan application been declined?", value=None)

    gr.Markdown("## 5. Loan Information") # Loan info
    with gr.Row():
        loan_amount_gbp = gr.Number(label="Requested loan amount (£)", minimum=1, precision=0, value=None)
        loan_term_months = gr.Dropdown(choices=[12, 24, 36, 48, 60, 72], label="Loan term in months", value=None)

    with gr.Row():
        loan_purpose = gr.Dropdown(
            choices=["Business", "Car", "Debt consolidation", "Education", "Holiday", "Home improvement", "Medical", "Other"], label="Loan purpose", value=None)

        has_guarantor = gr.Radio(choices=["Yes", "No"], label="Does the applicant have a guarantor?", value=None)

        application_channel = gr.Dropdown(choices=["Online", "Branch", "Broker", "Phone"], label="Application channel", value=None)

    predict_button = gr.Button("Assess default risk", variant="primary")   # Button to submit applicant information

    gr.Markdown("## 6. Prediction Results") # Display prediction results
    gr.Markdown( # Explain classification threshold
        f"**Classification threshold: {threshold:.0%}**\n\n" # Allows variable to be inserted into text from savled model, converting it to % whsilt creating nre line
        f"- Lower risk of default: probability below {threshold:.0%}.\n"
        f"- Higher risk of default: probability of {threshold:.0%} or above.")
    gr.Markdown(
        "**Why was 35% selected?** "
        "The threshold was selected through five-fold cross-validation because it achieved the highest F1-score among the thresholds investigated for the Gradient Boosting model." \
        "Although higher thresholds achieved slightly better accuracy, the selected threshold improved the identification of applicants who defaulted," \
        "while maintaining a balance between precision and recall.")
    
    with gr.Row():
        probability_output = gr.Textbox(
            label="Estimated default probability",
            interactive=False)

        classification_output = gr.Textbox(
            label="Risk Classification",
            interactive=False)

    gr.Markdown("## 7. Plain English Explanation") # Explanation for non tech users

    plain_english_output = gr.Textbox( label="Understanding the prediction", lines=10, interactive=False)

    gr.Markdown("## 8. Individual SHAP Explanation")
    gr.Markdown("SHAP identifies how individual features contribute towards applicants predicted default risk.")

    shap_graph_output = gr.Plot(label="Individual SHAP contributions")

    gr.Markdown("**Interpreting the graph:** Red bars represent contributions towards higher default risk, whilst green bars represent " \
    "contributions towards lower default risk. Longer bars represent greater influence.")

    shap_output = gr.Dataframe(
        label="Top 10 influential features",
        interactive=False
    )

    gr.Markdown("SHAP values indicate the direction and strength of each features contribution to the prediction," \
    "rather than a percentage change in default probability.")

    gr.Markdown("## 9. Individual LIME Explanation")
    gr.Markdown("LIME generates variations of the applicant's information to estimate how individual features influence the prediction.")

    lime_graph_output = gr.Plot(label="Individual LIME contributions")

    gr.Markdown("**Interpreting the graph:** Red bars represent contributions towards higher estimated default risk, " \
    "whilst green bars represent contributions towards lower estimated default risk within LIME's local approximation.")

    lime_fidelity_output = gr.Textbox(
        label="LIME local fidelity (R²)",
        interactive=False
    )

    gr.Markdown("A fidelity score closer to 1 indicates a better local approximation of the prediction model. This score doesn't represent prediction accuracy.")
    gr.Markdown("**Limitation:** LIME may generate unrealistic applicant circumstances. Its explanations should be interpreted " \
    "alongside SHAP to support human review.")

    predict_button.click( # Connect prediction button to prediction function
        fn=predict_applicant,
        inputs=[age_years, num_dependents, years_at_current_address, region, employment_status, months_in_current_job, annual_income_gbp, monthly_expenses_gbp,  existing_debt_gbp,
            num_existing_credit_lines, has_savings_account, savings_balance_gbp, num_late_payments_24m, credit_history, checking_account_status, previous_application_declined,
            loan_amount_gbp, loan_term_months, loan_purpose, has_guarantor, application_channel],
        outputs=[probability_output, classification_output, shap_output, plain_english_output, shap_graph_output, lime_graph_output, lime_fidelity_output]
    )


# Launch application
app.launch()