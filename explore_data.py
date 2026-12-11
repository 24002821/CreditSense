#Checking and exploring the dataset
#target variable is default within 24months 
#0 is applicant did not default within 24 months and 1 is applicant defaulted within 24 months 

import pandas as pd

# Load the dataset
df = pd.read_csv("creditsense_applications.csv")

# Display the first five records
print("\nFirst Five Records")
print(df.head())

# Check the number of rows and columns
print("\nDataset Shape")
print(df.shape)

# Display column names and datatypes
print("\nDataset Information")
df.info()

# Check missing values
print("\nMissing Values")
print(df.isnull().sum())

# Check the target variable
print("\nDefault Percentages")
print((df["default_within_24m"].value_counts(normalize=True) * 100).round(2)) # Normalize=True converts count inro proportions & multipy by 100 to get %


# Identify categorical columns
categorical_columns = df.select_dtypes(include=["str"]).columns.drop("application_id") # ID is dropped as it contains unique identifier

print("\nCATEGORICAL VARIABLES")

for column in categorical_columns: # Loops through each categorical column

    print(f"\nColumn: {column}")

    print(df[column].value_counts()) # Prints all the different categories and how many times they appear


# Structural 0's check to ensure they are genuine and preserved when preparing dataset for ml
print("\nSTRUCTURAL ZERO INVESTIGATION")

# Filters the dataset to include only applicants whose employment status is uunemployed
# The results are stored in a new df called unemployed
unemployed = df[df["employment_status"] == "Unemployed"]

print("\nNumber of unemployed applicants:") # Heading for unemployed applicants
print(len(unemployed)) # Counts the number of unemployed applicants and prints the result

print("\nJob tenure for unemployed applicants:") # Heading for job tenure info
print(unemployed["months_in_current_job"].value_counts()) # Months in current job for unemployed applicants
# Helps identify whether unemployed applicants have 0 months of job tenure

# Check savings balances for applicants without savings accounts
print("\nSAVINGS ACCOUNT INVESTIGATION")

no_savings = df[df["has_savings_account"] == "No"] #Filters the dataset to include only applicants without savings accounts

print("\nNumber of applicants without savings accounts:") # Applicants without savings accounts
print(len(no_savings)) # No. of applicants without savings accounts

print("\nSavings balances:")
print(no_savings["savings_balance_gbp"].describe()) # Gets column for applicants without account and describes the savings balance column (count, mean, min, max)

# Checks missing savings balances
print("\nMISSING SAVINGS BY ACCOUNT STATUS")

print(
    df.groupby("has_savings_account")["savings_balance_gbp"] # Groups applicants with and without account savings
    .apply(lambda x: x.isnull().sum()) # Performs function on each group to count the number of missing values in the savings balance column
)

# Checking structural 0 heading 
print("\nStructural zero verification")

# Checking tge unemployed applicant to see if they recorded a job tenure greater or less than 0 months
unexpected_job_tenure = (unemployed["months_in_current_job"] != 0).sum()
# Selects the months_in_current_job column from unemployed applicants
# Compares each value against 0 using !=, meaning not equal to
# sum() counts how many applicants have a value that isn't 0

# Prints no. unemployed applicants whose job tenure isn't recorded as 0
print("\nUnemployed applicants with non zero job tenure:")
print(unexpected_job_tenure)


# Checking applicants without savings accounts to check if structural 0 pattern is consistent
unexpected_savings = (no_savings["savings_balance_gbp"] != 0).sum() # Compare savings balance and count how many applicants have a nonzero balance
# Get the savings_balance_gbp column from applicants who do not have a savings account

# Display the number of applicants without savings accounts who have a savings balance that is not £0
print("\nApplicants without savings accounts with non zero balances:")
print(unexpected_savings)


# Disaplays the final results to chech whether both investigations returned 0 unexpected value
if unexpected_job_tenure == 0 and unexpected_savings == 0:  # == checks whether a value is equal to 0 and means both conditions must be true

    print("\nBoth structural zero patterns are consistent.")  # If both conditions are true, print a confirmation message

else:

    print("\nUnexpected values found. Further investigation is required.")  # Otherwise, print a warning that the data requires investigation