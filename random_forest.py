# Random Forest model

from sklearn.pipeline import Pipeline # Connects different ML components and runs them in correct order
from sklearn.ensemble import RandomForestClassifier # Classification algorithm that uses multiple decision trees to make predictions
from preprocessing import MissingValueHandler, create_preprocessor # Import the missing value handler and preprocessing function from preprocessing.py


# Create a function that returns the random forest pipeline
# X contains the applicant features passed into the function
def create_random_forest_pipeline(X):

    # Create the preprocessor using the function imported from preprocessing.py
    # X contains the development features used to identify numerical and categorical columns
    preprocessor = create_preprocessor(X)


    # Random forest pipeline
    # It connects the different stages of ML to ensure data is prepared before model is trained
    model_pipeline = Pipeline(
        steps=[

            # First stage: Handles missing values, uses custom class, calculates replacements and preserves structural 0's
            ("missing_values", MissingValueHandler()),

            # Second stage: Prepares numerical and categorical features using StandardScaler and OneHotEncoder
            ("preprocessing", preprocessor),

            # Third stage: Trains the model using multiple decision trees to predict whether an applicant will default within 24 months
            ("model", RandomForestClassifier(
                n_estimators=100, # Creates 100 decision trees to make predictions
                random_state=42, # Ensures results are reproducible when running the model again
                n_jobs=-1 # Allows the model to use all available CPU cores during training
            ))
        ]
    )

    # Return the pipeline so it can be used for training and comparing models
    return model_pipeline