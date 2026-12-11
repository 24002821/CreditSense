# This file contains code for handling missing values and creating a preprocessing component for the machine learning model

from sklearn.base import BaseEstimator, TransformerMixin # Allows creation our own preprocessing component
from sklearn.compose import ColumnTransformer # Applying different preprocessing methods to numerical and categorical columns
from sklearn.preprocessing import OneHotEncoder, StandardScaler # 1HE converts categorical values into numerical values & SS standardises numerical values


# Handling missing values
# Use custom transformer called MissingValueHandler (prepares or changes data before ML uses it) to replace missing values with the median of the training dataset
# BaseEstimator allows the transformer to work with scikit-learn
# TransformerMixin provides methods used by preprocessing pipelines
class MissingValueHandler(BaseEstimator, TransformerMixin):  

    # The fit() method learns info from the training dataset
    # X contains applicant info used for training
    # y=None means the target variable isn't needed for calculation

    def fit(self, X, y=None): 

        # Creating copy so original dataset isn't changed
        X = X.copy()

        # Calculates median no. of years at current address & stores it in the transformer for later use
        self.address_median_ = X["years_at_current_address"].median() # median() ignores missing values when calculating the result

        # Select applicants who have a savings account & exclude those who don't have an account (structural 0's)
        savings_account_holders = X[X["has_savings_account"] == "Yes"]

        # Calculate the median savings balance for account holders
        # Store the median for use during preprocessing
        self.savings_median_ = savings_account_holders["savings_balance_gbp"].median() # Missing balances are ignored when calculating median

        # Return the transformer itself
        return self

    # The transform() method applies replacement values learned during fit() to supplied dataset
    def transform(self, X):

        # Creating copy so original dataset isn't changed
        X = X.copy()

        # Replace missing address values with the median calculated during the fit() stage
        X["years_at_current_address"] = (
            X["years_at_current_address"].fillna(self.address_median_)
        )

        # Identify applicants that have a savings account but savings balance is missing
        missing_savings = (
            (X["has_savings_account"] == "Yes")
            & (X["savings_balance_gbp"].isna()) # isna() checks whether a value is missing
        )   # & means both conditions must be true

        # Replace missing savings balances only for applicants that have a savings account
        X.loc[missing_savings, "savings_balance_gbp"] = self.savings_median_ # loc[] selects rows matching condition & column needing update

        # Return dataset with missing values handled
        return X

# Create a function to handle encoding and scaling of the dataset
# X contains the applicant features that need preprocessing
def create_preprocessor(X):

    # Selecting numerical features from dataset and storing column names in a list
    numerical_features = X.select_dtypes(include=["number"]).columns.tolist()

    # Selecting categorical features from dataset and storing column names in a list
    categorical_features = X.select_dtypes(include=["str"]).columns.tolist()

    # Created a ColumnTransformer to apply different preprocessing to numerical and categorical features
    preprocessor = ColumnTransformer(

        transformers=[

            # Apply StandardScaler to numerical features
            # This scales the numerical values so features with larger numbers don't dominate certain models
            ("num", StandardScaler(), numerical_features),

            # Apply OneHotEncoder to categorical features
            # Converts categorical values into numerical columns so the model can process them
            # handle_unknown="ignore" prevents errors if new categories appear during testing or prediction
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)

        ]
    )

    # Return the preprocessor so it can be used in the model pipelines
    return preprocessor