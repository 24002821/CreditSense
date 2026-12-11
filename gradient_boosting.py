# Gradient Boosting model pipeline

from sklearn.pipeline import Pipeline # Connects different ML components and runs them in correct order
from sklearn.ensemble import GradientBoostingClassifier # Classification algorithm that builds decision trees sequentially to improve predictions
from preprocessing import MissingValueHandler, create_preprocessor # Import the missing value handler and preprocessing function from preprocessing.py


# Create a function that returns the gradient boosting pipeline
# X contains the applicant features passed into the function
def create_gradient_boosting_pipeline(X):

    # Create the preprocessor using the function imported from preprocessing.py
    # X contains the development features used to identify numerical and categorical columns
    preprocessor = create_preprocessor(X)


    # Gradient boosting pipeline
    # It connects the different stages of ML to ensure data is prepared before model is trained
    model_pipeline = Pipeline(
        steps=[

            # First stage: Handles missing values, uses custom class, calculates replacements and preserves structural 0's
            ("missing_values", MissingValueHandler()),

            # Second stage: Prepares numerical and categorical features using StandardScaler and OneHotEncoder
            ("preprocessing", preprocessor),

            # Third stage: Trains the model using decision trees built sequentially to improve predictions
            ("model", GradientBoostingClassifier(
                n_estimators=100, # Creates 100 boosting stages to improve predictions
                learning_rate=0.1, # Controls how much each new tree contributes to improving the model
                max_depth=3, # Limits the depth of each decision tree to help reduce overfitting
                random_state=42 # Ensures results are reproducible when running the model again
            ))
        ]
    )

    # Return the pipeline so it can be used for training and comparing models
    return model_pipeline