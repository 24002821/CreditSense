# CreditSense – Loan default prediction system

# Project overview
CreditSense is an explainable artificial intelligence prototype developed for MeridianCredit.
The system uses machine learning to estimate the probability of an applicant defaulting on a loan within 24 months of the application.
CreditSense combines statistical techniques and machine learning algorithms to spot patterns in historical data and estimate unknown or future outcomes with Explainable Artificial Intelligence (XAI) techniques to provide technical and plain english explanations for individual predictions.
The system is intended to support human judgement rather than replace lending professionals or make automatic lending decisions.

*DISCLAIMER*  !Please read `Decisions_and_Assumptions.md` and `MODEL_CARD.md` to fully understand the project!

# Project objectives
Develop a machine learning to predict loan default risk.
Compare different machine learning algorithms and configurations.
Investigate the impact of classification thresholds and class weighting.
Assess predictive performance across demographic groups.
Provide individual explanations using SHAP and LIME.
Provide accessible plain english explanations.
Develop an interactive application for individual applicant assessments.
Consider responsible AI principles, transparency and human review.

# Key features
Individual loan default risk prediction.
Estimated probability of default.
Higher and lower risk classification.
Interactive Gradio interface.
Applicant input validation.
Calculation of engineered financial features.
Handling of missing optional numerical values.
Individual SHAP explanations and visualisations.
Individual LIME explanations and visualisations.
LIME local fidelity score.
Plain english explanations and notices.
Classification threshold performance visualisation.

# Dataset
The project uses the supplied synthetic CreditSense dataset, representing 6,000 UK loan applications.

Dataset files:
`creditsense_applications.csv`
`data/creditsense_data_dictionary_ORIGINAL.csv`

The target variable is `default_within_24m`
0: Applicant didn't default within 24 months.
1: Applicant defaulted within 24 months.

The dataset was divided into:
Development 85% (5100 applications)
Held out 15% (900 applications)
Used stratified splitting and a fixed random state of 42.

The final model uses 21 original predictive features and 3 engineered financial features:
Debt to income ratio.
Monthly disposable income.
Loan to income ratio.
Some selected demographic variables were excluded from model training but kept in the original dataset for fairness assessment.

# Machine learning model
The machine learning algorithms investigated were
Logistic Regression.
Random Forest.
Gradient Boosting.

The algorithms were evaluated using five fold stratified cross validation on the development dataset. Class weighting and different classification thresholds
were investigated to assess their impact on predictive performance. Gradient Boosting was selected because it achieved the highest mean F1-score across the 25 evaluated model and threshold configurations.

# Final model configuration
Algorithm - Gradient Boosting
Number of estimators - 100
Learning rate - 0.1
Maximum tree depth - 3
Random state - 42
Classification threshold - 0.35
Selected design constraint - minimum recall of 60%
The recall floor was established during the final review of the model but he original model selection was based on the highest mean F1-score.

# Classification threshold
Applicants are classified by thresholf of 35%:
Probability below 35%: Lower risk of default.
Probability equal to or above 35%: Higher risk of default.
The threshold 35% was chosen because it provided a better balance between precision and recall than the usual threshold of 50% among the evaluated gradient boosting configurations.

# Final model prformance
The model was evaluated using the separate held out test dataset containing 900 applications.
Accuracy - 80.3%
Precision - 60.2%
Recall - 67.83%
F1-score - 63.8%
ROC-AUC - 0.841
Average precision - 0.676

# Confusion matrix
Outcome     PLR   PHR
No default  567   103
Default      74   156
Outcome = actual outcome from model
PLR = predicted lower risk
PHR = predicted higher risk

The model met the selected minimum recall constraint of 60% on both the development and held out test datasets.
These results represent performance only on the supplied synthetic dataset.

# Explainable artificial intelligence

# SHAP
SHAP was used to investigate global model behaviour and explain individual applicant predictions. The application presents 10 most influential processed features for an individual prediction through a graph and contribution table. Positive SHAP contributions mean an increase in predicted default risk while negative contributions mean a decrease. SHAP contributions are indicated on the models raw output scale and shouldn't be interpreted as percentage changes in default probability.

# LIME
LIME was implemented to provide local explanations for individual applicants using the original predictive features. Different LIME configurations were investigated through configuration comparison and stability testing.
The selected configuration uses
Kernel width - 1.0
Numerical discretisation - Enabled
Perturbed samples - 5,000
Explanatory features - 10
Random seed - 42

The application also displays the local fidelity score to show how well LIME approximates the model within the local neighbourhood.
SHAP and LIME use different contribution scales.

# Plain english explanations
The application provides explanations of individual predictions using SHAP contributions. These are meant to help users understand the main factors contributing towards the predicted risk. Simulated notices and suggested next steps are provided for assessments but application doesn't implement an actual or human review serviceas it mentions that is available.

# Technologies/libraries used
Python - programming language
Pandas - data preparation and manipulation
NumPy - numerical calculations
SciPy - scientific and statistical calculations
Scikit-learn - machine learning and evaluation
Joblib - model persistence
Matplotlib - graphs and visualisations
Seaborn - statistical visualisations
SHAP - global and individual model explanations
LIME - local applicant explanations
Gradio - interactive application interface

# Main project files

# Application files
`app.py`- CreditSense application
`creditsense_model.joblib` - saved trained model and preprocessing pipeline
`applicant_explanations.py` - SHAP and plain english explanations
`lime_applicant_explanations.py` - individual LIME explanations
`preprocessing.py` - missing value handling and preprocessing
`train_model.py` - dataset preparation and splitting
`creditsense_applications.csv` - dataset and LIME background data preparation
`visualisations/threshold_performance.png` - classification threshold performance graph
`requirements.txt` - required python dependencies

# Model development and evaluatio
`experiments/explore_data.py` - data analysis
`logistic_regression.py` - logistic regression implementation
`random_forest.py`- random forest implementation
`gradient_boosting.py` - gradient boosting implementation
`experiments/compare_models.py` - algorithm comparison
`experiments/class_weight_comparison.py`-  class weighting comparison
`experiments/combined_comparion.py` - combined model and threshold comparison
`experiments/threshold_comparison.py` - classification threshold compariso
`experiments/fairness_analysis.py` - fairness assessment
`experiments/final_model_evaluation.py` - held out test evaluation
`save_model.py` -  saving the selected trained model
`experiments/incorrect_prediction_example.py` - incorrect prediction investigation

# Explainable AI development
`experiments/explain_predictions.py` - SHAP investigation
`experiments/lime_explanations_improved.py` - improved LIME implementation
`experiments/lime_configuration_comparison.py` - LIME configuration investigation
`experiments/lime_stability_comparison.py` - LIME stability testing
`experiments/lime_stability_analysis.py` - analysis of LIME stability results

Additional CSV, PNG and HTML files have experimental results, performance visualisations and explanation evidence. They can be reviewed for further explanations if necessary, but aren't required for the program.

# Installation Instructions

# Requirements
Python 3.12.10.
Python package manager (pip).
Terminal or development environment such as VS Code.
The projct was developed and tested using Windows.

# Step 1 – get the project
Download the CreditSense repository and open the project folder in VS Code or a terminal.

# Step 2 – Create a virtual environment (venv)
Open PowerShell within the project directory.
Create a virtual environment using Python 3.12 and activate it

# Step 3 – Install libraries
Install the required Python libraries.
The required library versions are documented in `requirements.txt`.

# Running CreditSense
Ensure the saved model, dataset and required application files are available within the project directory.
Gradio will display a local application URL in the terminal.
Open the displayed URL in a web browser to access CreditSense.
The saved model is loaded when the application starts.
Only load the supplied Joblib model from a trusted source.

# Using the application
1. Launch CreditSense.
2. Enter the applicants personal information.
3. Enter employment and financial information.
4. Enter credit history and existing financial commitments.
5. Enter the requested loan details.
6. Review all entered information and pre-filled values.
7. Click the assess default risk button.
8. Review the estimated default probability and risk classification.
9. Read and check the plain english explanation, SHAP graph and contribution table, LIME explanation and local fidelity score.

Years at the current address and savings balance can be left blankwhere appropriate. All other required information must be provided before an assessment can be completed otherwise it will throw an error.

# Testing and evaluation
Testing was carried out throughout the development of CreditSense.
The evaluation included:
- five fold stratified cross validation
- algorithm comparison
- class weighting comparison
- classification threshold comparison
- final held out test evaluation
- fairness assessment
- global and individual SHAP explanations
- LIME configuration comparison
- LIME stability testing
- individual prediction consistency checks
- lower and higher risk applicant testing
- missing optional input testing
- invalid and contradictory input testing
- independent classification threshold boundary testing
- investigation of an incorrect prediction

It demonstrated that the selected functions worked as needed for what was being tested.

# Responsible AI and gairness
Fairness was assessed using ou of fold predictions from the development dataset.
The assessment checked differences in:
Higher risk prediction rates.
False positive rates.
False negative rates.

Differences in error rates were identified across demographic groups with housing status having the largest differences in false positive and false negative rates. Although selected demographic variables were excluded from model training other predictive variables may reflect demographic characteristics but fairness mitigation techniques weren't implemented within the scope of this project. The system has technical explanations, plain english explanations and suggested human review procedures to support transparency and responsible AI principles. However, CreditSense is a prototype and doesn't demonstrate regulatory compliance or suitability for real world lending decisions.

# Limitations
- The model was developed using synthetic data
- Incorrect predictions are still possible
- Monthly disposable income doesn't account for tax or other deductions
- Fairness differences are present across demographic groups
- Age remains a predictive variable and requires further justification for Equity Act 2010
- SHAP explanations don't establish causal relationships
- LIME explanations can have low local fidelity
- LIME perturbations may generate unrealistic applicant circumstances
- Hyperparameter optimisation is limited
- Functional testing doesn't cover every applicant circumstance possible
- Human review and correction procedures are suggested rather than implemented
- Continuous monitoring is proposed rather than operational

Further validation, fairness assessment, regulatory review and monitoring would be required before real world deployment.

# Supporting documentation
Further information regarding the model and development process can be found on:
[Model Card](MODEL_CARD.md)
[Decisions and Assumptions](Decisions_and_Assumptions.md)
[Data Dictionary](data/data/creditsense_data_dictionary_ORIGINAL.csv.xlsx)
[Installation Requirements](requirements.txt)

# Repository organisation

- `data/` - Dataset dictionaries
- `experiments/` - Model development, evaluation and explainability experiments
- `results/` - Experimental results and evaluation metrics
- `visualisations/` - Generated graphs and HTML explanations
- `tests/` - Application and explanation testing scripts
- `evidence/` - Supporting testing evidence

# Running experiments and tests
All commands should be executed from the repository root directory
using the configured Python environment.

To launch the application:

    python app.py

To run the model comparison:

    python -m experiments.compare_models

To run the final model evaluation:

    python -m experiments.final_model_evaluation

To run the threshold boundary test:

    python -m tests.test_threshold

To test individual applicant explanations:

    python -m tests.test_applicant_explanations

To test individual LIME explanations:

    python -m tests.test_lime_applicant_explanations

# Academic purpose
The project shows the application of machine learning, explainable artificial intelligence, model evaluation and responsible AI considerations within a simulated lending environment. CreditSense is intended for educational and demonstration purposes only. It should not be used to make actual lending decisions.
Thank you for reading :)
