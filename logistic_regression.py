 # Logistic Regression model pipeline

from sklearn.pipeline import Pipeline # Connects different ML componenets and runs them in correct order
from sklearn.linear_model import LogisticRegression # Classification algorithm that predicts the probability of two possible outcomes
from preprocessing import MissingValueHandler, create_preprocessor # Import the missing value handler and preprocessing function from preprocessing.py


# Create a function that returns the logistic regression pipeline
# X contains the applicant features passed into the function
def create_logistic_regression_pipeline(X):

    # Create the preprocessor using the function imported from preprocessing.py
    # X contains the development features used to identify numerical and categorical columns
    preprocessor = create_preprocessor(X)



    # Logistic regression pipeline
    # It connects the different stages of ML to ensure data is prepared before model is trained
    model_pipeline = Pipeline(  # Pipeline connects different ML components and runs them in the correct order
        steps=[

            # First stage: Handles missing values, uses custom class, calculates replacement and preserves structural 0's
            ("missing_values", MissingValueHandler()),

            # Second stage: Prepares numerical and categorical features, preprocessor is ColumnTransformer, uses StandardScaler and OneHotEncoder
            ("preprocessing", preprocessor),

            # Third stage: Trains the model, uses logistic regression algorithm to predict whether an applicant will default on their loan within 24 months
            ("model", LogisticRegression( # Alorithm used for prediction
                max_iter=1000,  # Allows alorithm 1000 iterations to find suitable model coefficients
                random_state=42  # random_state=42 makes results reproducible when randomness is used by the algorithm
            ))
        ]
    )

    # Return the pipeline so it can be used for training and comparing models
    return model_pipeline