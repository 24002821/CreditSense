# This file trains and saves the final CreditSense prediction model
# The saved model will be loaded by the Gradio application
import joblib
from train_model import prepare_data
from gradient_boosting import create_gradient_boosting_pipeline

X_dev, X_test, y_dev, y_test = prepare_data() # Load dev and test datasets

model_pipeline = create_gradient_boosting_pipeline(X_dev) # Create selected gradient boosting pipeline

model_pipeline.fit(X_dev, y_dev) # Train model using dev dataset only as  test dataset is not used for training

# Save trained model and selected classification threshold
model_data = {
    "pipeline": model_pipeline,
    "threshold": 0.35,
    "features": X_dev.columns.tolist()}

joblib.dump(model_data, "creditsense_model.joblib")