# This file contains the training of the models and ensures its not loaded automatically 
#The target variable is the outcome we want to predict
# In this assignment, we want to predict whether an applicant will default on their loan within 24 months
# 0 means the applicant did not default within 24 months & 1 means the applicant defaulted within 24 months

from pathlib import Path

import pandas as pd # Import the pandas library
from sklearn.model_selection import train_test_split # Divides a dataset into separate groups


# Create a function to prepare the dataset for machine learning
# This allows other Python files to use the same development and testing data
def prepare_data():
    
    # Reads the CSV file and stores in df
    df = pd.read_csv(Path(__file__).with_name("creditsense_applications.csv"))

    # Display the number of applications in the dataset
    print("Total applications:", df.shape[0]) # shape[0] returns the number of rows

    # Display the number of columns in the dataset
    print("Total columns:", df.shape[1]) # shape[1] returns the number of columns

    # Store the target variable (if applicant defaulted within 24m) in y
    y = df["default_within_24m"]

    excluded_columns = [
        "application_id", # Is an unique identifier, not need for prediction
        "default_within_24m", # Target variable to be predicted by model
        "sex", # Reserved for fairness assessment also responsible AI design decision (protected characteristic under the UK Equality Act 2010)
        "marital_status", # Reserved for fairness assessment also responsible AI design decision
        "residency_status", # Reserved for fairness assessment also responsible AI design decision
        "housing_status" # Reserved for fairness assessment also responsible AI design decision (to reduce reliance on proxy variables)
        # Colums will be kept in original dataset for fairness assessmeent
    ]

    # Removing the excluded columns from the predictive dataset & storing the remaining columns in X
    X = df.drop(columns=excluded_columns)

    # Prints the number of predictive features
    print("\nNumber of predictive features:", X.shape[1])

    # Prints a heading for the selected features
    print("\nFeatures selected for prediction:")

    # Prints the name so we can check which features are included
    for column in X.columns: # Loops through each column name in X
        print(column)

    # 15% will be reserved for final testing & 85% will be used for model development
    # The dev data will be used with 5-fold stratified cross validation as they allow for tarining and validating the model on different sections
    # And its better for a group testing performance instead of one
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,                  # X_dev stores applicant info for development & X_test stores applicant info for final testing
        y,                  # y_dev stores actual outcomes for development applicants & y_test stores the actual outcomes for testing applicants
        test_size=0.15,     # 15% of applications are kept for testing
        random_state=42,    # Ensures the same split is created each time we run the program
        stratify=y          # Ensures the same proportion of defaults and non defaults in both datasets
    )

    # Prints a heading to organise the terminal output
    print("\nDevelopment and test data") # n/ creates a new line before the heading (easier to read in term)

    # Counting the number of applications in each dataset
    # len() returns the number of records
    print("\nDevelopment applications:", len(X_dev))
    print("Testing applications:", len(X_test))

    # Prinrs the number of predictive features in the dev dataset to confirm that it contains all 21 selected features
    print("Development features:", X_dev.shape[1])   # shape[1] returns the number of columns

    # Display the number of predictive features in the testing dataset
    # This helps confirm that both datasets contain the same predictive features
    print("Testing features:", X_test.shape[1])

    # Prints a heading for the development data
    print("\nDevelopment target distribution")

    # value_counts() counts how many applicants have
    # a target value of 0 or 1
    print(y_dev.value_counts())

    # Prints the percentage of defaults and non defaults
    print("\nDevelopment percentages:")

    # Normalise=True converts the counts into proportions
    # Multiplying by 100 convert results into percentages
    # round(2) rounds the % to 2 decimal places
    print((y_dev.value_counts(normalize=True) * 100).round(2))

    # Heading for the testing data
    print("\nTesting target distribution")

    # Count the number of defaults and non defaults in the testing dataset
    print(y_test.value_counts())

    # Percentages in the testing dataset
    print("\nTesting percentages:")

    # Calculate and display the percentages
    print((y_test.value_counts(normalize=True) * 100).round(2))

    # Feature engineering
    # Creates new features using existing columns which may help the model identify patterns in loan default risk
    # 3 financial features will be created to provide additional info about an applicants debt and affordability
    print("\nFeature engineering")

    # Debt to income ratio
    # Divide applicants existing debt by their annual income (measures existing debt compared to income)
    # Higher ratio means  applicant has more debt compared to income

    # Create the new feature in the development dataset
    X_dev["debt_to_income_ratio"] = (
        X_dev["existing_debt_gbp"] / X_dev["annual_income_gbp"]
    )

    # Create the same feature in the testing dataset
    # Both datasets must contain the same features
    X_test["debt_to_income_ratio"] = (
        X_test["existing_debt_gbp"] / X_test["annual_income_gbp"]
    )

    # Monthly disposable income
    # This is an estimate as annual income is gross (before tax) and recorded expenses may not be declared

    # Calculate feature for dev dataset
    X_dev["monthly_disposable_income"] = (
        (X_dev["annual_income_gbp"] / 12) - X_dev["monthly_expenses_gbp"]  # Subtract monthly expenses to estimate how much income remains
    )   # Divide annual income by 12 to estimate monthly income

    # Same feature but for the test dataset
    X_test["monthly_disposable_income"] = (
        (X_test["annual_income_gbp"] / 12) - X_test["monthly_expenses_gbp"]
    )

    # Loan to income ratio
    # A higher ratio means requested loan is larger compared to income (higher risk of default)

    # Calculate feature for dev dataset
    X_dev["loan_to_income_ratio"] = (
        X_dev["loan_amount_gbp"] / X_dev["annual_income_gbp"]
    )  # Divide requested loan amount by the applicants annual income (to compare loan vs income affordability)

    # Same feature but for the test dataset
    X_test["loan_to_income_ratio"] = (
        X_test["loan_amount_gbp"] / X_test["annual_income_gbp"]
    )

    # Verify the new features
    # Display the number of features after feature engineering
    # Originally selected 21 features and have added another 3

    print("\nDevelopment features:", X_dev.shape[1])
    print("Testing features:", X_test.shape[1])

    # Display the first five records of the newly created features (to check calculations have been applied correctly)
    print("\nNew financial features:")

    print(
        X_dev[
            [
                "debt_to_income_ratio",  # (ratio of their annual income that is debt)
                "monthly_disposable_income",  # (estimated monthly income after expenses)
                "loan_to_income_ratio"  # (ratio of their annual income that is the requested loan amount)
            ]
        ].head()
    )

    # Encoding and Scaling
    # Logistic regression requires all input features to be numerical values
    # Convert categorical features into numerical values and standardise numerical features before training
    print("\nEncoding and Scaling")

    # Identify numerical features
    numerical_features = X_dev.select_dtypes( # Selects columns containing numerical values (like income and loan amount)
        include=["number"] # include=["number"] identifies columns with numerical data types
    ).columns.tolist() # columns. returns the selected column names & tolist() converts them into a list

    # Identify categorical features
    categorical_features = X_dev.select_dtypes(  # Select columns containing text values (like employment status and loan purpose)
        include=["str"]  # include=["str"] selects text columns in pandas 3
    ).columns.tolist() # columns. returns the selected column names & tolist() converts them into a list

    # Display selected features
    # Prints the no. of numerical features
    print("\nNumber of numerical features:", len(numerical_features)) # len() counts how many feature names are stored in the list

    # Prints the no. of categorical features
    print("Number of categorical features:", len(categorical_features))

    # Prints the numerical feature names
    print("\nNumerical features:")
    for column in numerical_features: # Loops through list and prints each numerical feature
        print(column)

    # Display the categorical feature names
    print("\nCategorical features:")
    for column in categorical_features: # Loops through list and prints each categorical feature
        print(column)

    # Return the prepared datasets so they can be used for training and comparing models
    # X_dev and y_dev will be used for model development and cross validation
    # X_test and y_test will be reserved for final model evaluation
    return X_dev, X_test, y_dev, y_test

# Only run the dataset preparation when train_model.py is executed directly
# Prevents the code from running automatically when imported by another Python file
if __name__ == "__main__":

    # Call the function to prepare the dataset
    X_dev, X_test, y_dev, y_test = prepare_data()
