This file will include decisions and assumptions made throughout this project .

# For LR pipeline
Pipeline contains three stages:
 1. Handling missing values
 2. Encoding categorical features and scaling numerical features
 3. Training the Logistic Regression model

# max_iter=1000
This sets the maximum number of iterations Logistic Regression can use during training.
The default is 100, but we've increased it to 1,000 to give the algorithm more opportunities to converge.

# Using Logistic Regression as our baseline model. A baseline is a starting point that allows us to compare other machine learning models against it
For CreditSense, i will evaluate three algorithms:
        Model          -           Why we're using it
Logistic Regression    -    Provides an interpretable baseline for predicting loan defaults.
Random Forest          -    Combines multiple decision trees and can identify more complex relationships between features.
Gradient Boosting      -    Builds trees sequentially to correct previous prediction errors and may improve predictive performance.

# Dataset splitting and reporductibility 
Split the dataset into 85% development (ddev) data (5,100 applications) and 15% test data (900 applications). This allowed a larger proportion of the dataset to be used for model training and cross validation and keeping a separate dataset for the final evaluation.
Stratified splitting was also used due to the imbalance between applicants who defaulted and those who did not. This ensured that similar proportions of both classes were maintained across the two datasets.
A fixed random state of 42 was used to ensure reproducibility of the dataset split and allow consistent comparisons throughout the development process.

The held-out test dataset was not used for model selection or classification threshold selection to reduce the risk of getting overly optimistic performance results.

# Use 5 fold stratified cross validation on the 5,100 development applications
Each model will be evaluated using the same cross validation folds to make the comparison fair.
Compare metrics include:
- Accuracy: How many predictions were correct overall.
- Precision: Of the applicants predicted to default, how many actually defaulted?
- Recall: Of the applicants who actually defaulted, how many did the model identify?
- F1-score: Balances precision and recall.
- ROC-AUC: Measures how well the model distinguishes between defaults and non-defaults across different thresholds.
Because dataset is imbalanced, the best model won't be selected based on accuracy alone.

# Code assumes annual_income_gbp is greater than zero & doesn't take into consideration taxes

# Feature engineering and financial assumptions 
Madde three additional predictive features to give the model with more context regarding an applicants financial circumstances:
Debt to income ratio: proportion of existing debt in relation to the applicants annual income.
Monthly disposable income: estimated amount of money remaining after monthly expenses have been deducted.
Loan to income ratio: size of the requested loan in relation to the applicants annual income.
These features were introduced because individual financial values may not provide sufficient context. For example, two applicants requesting the same loan amount may have significantly different annual incomes and financial circumnstances.

An assumption was made when calculating monthly disposable income, as annual income was divided by 12 without accounting for tax or other deductions. Therefore, this feature should be considered an estimate rather than it being an accurate representation of the applicants actual disposable income.
Annual income must also be greater than zero to prevent division by zero when calculating the financial ratios.

# Categorical and ordinal encoding 
One hot encoding was used in order to convert categorical variables in numerical format that could be processed by the machine learning algorithms.
While some of the variables may appear to be ordinal like credit history and status of the account, it is still debatable if assigning the numerical order to them would provide accurate interpretation and alter the connection with the loan default risk.
This means that someone who is not an account holder may not necessarily be riskier in terms of loan default than someone with negative balance.
To avoid predetermining the order and thus misrepresenting the real relations one hot encoding was used.
Although one hot encoding can lead to more features after preprocessing, in the current case it was acceptable as the dataset is not excessively big and number of categories is acceptable for a practical approach so it was a justified trade off.

# Preprocessing decisions
Median imputation was chosen to handle missing numerical values as the median is less sensitive to extreme values compared to the mean. This is important when dealing with financial information as values can vary significantly between applicants.
StandardScaler was used to standardise numerical features so that differences in their original scales would not disproportionately influence logistic regression. Although random forest and gradient boosting don't require feature scaling, a consistent preprocessing approach was maintained across the three algorithms.
A decision was made to incorporate preprocessing within the machine learning pipelines. This ensured that preprocessing parameters were calculated using the relevant training data within each cross validation fold instead of the entire dataset reducing the risk of data leakage.
One hot encoding was also configured to ignore unknown categories, allowing the prediction pipeline to process previously unseen categories without generating an error.

# Model configuration and experiments
Gradient boosting model was configured using these hyperparameters:
Number of estimators: 100
Learning rate: 0.1
Maximum tree depth: 3
Random state: 42
These parameters were kept to maintain a consistent model configuration throughout the experiments. More importance was given to comparing different algorithms, classification thresholds and class weighting approaches rather than extensive hyperparameter optimisation.

Classification thresholds of 0.30, 0.35, 0.40, 0.45 and 0.50 were tested to determine if reducing the classic threshold of 0.50 could improve the identification of applicants who defaulted whilst maintaining an acceptable balance between precision and recall.

# Model comparison and choice - from combined comparison results
Gradient Boosting achieved the highest mean F1-score of 63.3%. It also achieved the highest accuracy and precision of the five configurations at a classification threshold of 0.35. This suggests that it provides a useful balance between identifying applicants who default and avoiding incorrectly flagging applicants who would repay their loans.

However, logistic regression with class weighting at a classification threshold of 0.50 achieved a higher recall of 74.7%. This means it identifies more actual defaults but incorrectly flagging more applicants.

Gradient Boosting produces:
- 437 fewer false positives.
- 128 more false negatives.
This is an important trade off.
Balanced Logistic Regression identifies more defaults but also incorrectly flags substantially more applicants.
In a lending system a lot of false positives means applicants being unnecessarily referred for additional checks or potentially denied credit if the predictions was used to make automatic decisions.

# Threshold comparison chart 
The graph demonstratess that:
Accuracy increases slightly as the threshold increases
Precision increases which means less applicants are incorrectly classified as higher risk
Recall decreases meaning more actual defaults are missed
F1 score reaches its highest point at 35% threshold
Therefore, I chose a classification threshold of 35% over 50%, as although the 50% threshold provided slightly better accuracy, it was less effective at identifying applicants who actually defaulted.

# Class imbalance 
Following the tests done, i decidedf to not use class weighting in the final model. Although class weighting improved recall and F1-score for Logistic regression and random forest, it also decreased precision and increased the number of false positives. The selected gradient boosting configuration achieved a higher F1-score, providing a better balance between precision and recall.

Logistic Regression
Class weighting increased recall from 47.0% to 74.7% an improvement of 27.7% points.
This means the balanced model identifies approximately three quarters of applicants who actually default
However precision decreased from 68.1% to 50.4% meaning approximately half of the applicants flagged as likely to default would not actually default.

Random Forest
Class weighting increased recall from 41.7% to 59.2% an improvement of 17.5% points.
Its F1-score also improved from 53.0% to 60.4%. However precision decreased from 73.1% to 61.7%.

This means that class weighting has changed the models classification behaviour but it hasn't improved their ability to rank applicants by default risk.
For example Logistic Regression ROC-AUC remained almost the same:
Original: 0.825
Balanced: 0.824
This is important because it suggests that class weighting mainly changes how applicants are classified rather than improving risk discrimination.

# Dropped columns for fairness and bias
excluded_columns =
"application_id", # Is an unique identifier, not need for prediction
"default_within_24m", # Target variable to be predicted by model
"sex", # Reserved for fairness assessment also responsible AI design decision (protected characteristic under the UK Equality Act 2010)
"marital_status", # Reserved for fairness assessment also responsible AI design decision
"residency_status", # Reserved for fairness assessment also responsible AI design decision
"housing_status" # Reserved for fairness assessment also responsible AI design decision (to reduce reliance on proxy variables)
        # Colums will be kept in original dataset for fairness assessmeent

# Fairnes assessment decisions
I used out of fold predictions from development dataset to assess fairness across demographic groups. This allowed fairness to be assessed without using the held out test dataset during model development.

Three metrics were used for fairness assessment:
Higher risk prediction rate: differences in how often applicants from different demographic groups were classified as higher risk.
False positive rate: if applicants from particular groups were more often incorrectly classified as higher risk.
False negative rate: if actual defaults were more oftem missed within particular groups.
These metrics were selected because overall accuracy itsefl may hide differences in predictive performance across demographic groups.

Age was kept as a predictive variable but sex, marital status, residency status and housing status were excluded. However, age is a protected characteristic under the Equality Act 2010, and its inclusion would require further assessment and justification before real world deployment.

Housing status had the largest differences in false positive and false negative rates. This showed that excluding demographic variables from model training does not really remove potential bias, as other predictive variables may indirectly reflect demographic characteristics.
A higher false positive rate could result in applicants from particular groups being classified as higher risk despite not defaulting and a higher false negative rate could result in actual defaults being overlooked more often within particular groups.

Differences in error rates were considered as indicators of potential fairness concerns rather than evidence of discrimination but they demonstrate the need for further investigation, fairness mitigation and continuous monitoring before the model could be suitable for real world lending decisions. However I chose not to take further action like fairness mitigation techniques following the assessment so they are still a limitation of the developed model.

# STtructural 0's
This is one of the most important sections of exploration.
Unemployed applicants output shows:
Number of unemployed applicants:
227

Job tenure for unemployed applicants:
months_in_current_job
0    227

All 227 unemployed applicants have zero months in their current job.

verification also returned:
Unemployed applicants with non-zero job tenure:
0

This supports treating these zeros as structural zeros rather than missing values.
Should be preserved during preprocessing.

Applicants without savings accounts
output shows:
Number of applicants without savings accounts:
2505

Their savings balances are all £0.

verification returned:
Applicants without savings accounts with non-zero balances:
0

Additionally:
MISSING SAVINGS BY ACCOUNT STATUS
No       0
Yes    258

This confirms that all 258 missing savings balances belong to applicants that have a savings account.
Therefore, decision to calculate the savings median using only account holders is appropriate.
MissingValueHandler in preprocessing.py follows this approach correctly.

# Model joblib amd deployment 
Saved the trained GB model using Joblib. The saved file has the trained pipeline, selected classification threshold and required predictive features.
Saving the entire pipeline insted of just the trained classifier means that the same preprocessing methods and parameters are applied when assessing new applicants. This allows the model to be reused without requiring retraining each time the application is launched.

Gradio was chosen to develop the application interface due to its compatibility with python, interactive input fields, textual explanations and visualisations within a single interface.
The application was developed as a locally running prototype to demonstrate the practical use of CreditSense.

# App gradio design and inputs validationh
I fivided the application interface into sections to make it easier for users to enter applicant information and interpret the prediction results.

Input validation was implemented to prevent missing required information, invalid values and contradictory applicant circumstances. For example, annual income and the requested loan amount must be greater than zero and unemployed applicants cann't have more than 0 months duration in their current employment.

Years at current address and savings balance were kept as optional inputs because the preprocessing pipeline was designed to handle missing values for these features. This also prevents users from having to provide inaccurate or false information simply to complete the assessment, so the model won't throw an error for those missing values.

Both SHAP and LIME explanations and graphs were implemented into the app to provide technical explanations for individual predictions and plain en explanations were implemented to make the results more accessible to users without technical knowledge.

The predicted default probability and risk classification are shown separately to allow users to understand the estimated risk rather than relying on a binary classification.

A disclaimer was included to dispaly that CreditSense is a prototype intended to support human judgement rather than replace it.

# Reproductibiliy and functiona testign
A fixed random seed of 42 was used in the final LIME configuration to improve the reproducibility of individual explanations. A new LIME explainer was created for each assessment to reduce variations between repeated assessments of the same applicant.
Prediction consistency checks have been implemented to compare the probability gotten from the saved model against the probability obtained through LIME's prediction function. This was important because LIME requires applicant info to be changed into numbers before being passed through the prediction pipeline.

Functional testing was carried out using different applicant circumstances, including lower risk and higher risk applicants, missing optional values and invalid or contradictory inputs.

Boundary testing was also carried out to check the classification logic at the selected thresholds:
A probability of 34.99% was classified as lower risk.
A probability of 35.00% was classified as higher risk.
A probability of 35.01% was classified as higher risk.
This confirmed that probabilities equal to or greater than the selected classification threshold are classified as higher risk.
The testing provefd that the selected application functions operated as intended but it doesn't ensure that all of the possible applicant circumstances or unexpected inputs have been tested fro.

# Explain predictions 
Trains the Gradient Boosting model using development data.
Calculates SHAP values for a lower-risk applicant.
Calculates SHAP values for a higher-risk applicant.
Identifies the ten most influential features.
Generates technical explanations and plain-English explanations.
Saves SHAP explanations as CSV files.

# Shap summary plot 
plot shows the 15 most influential processed features across 200 development applicants. The features are arranged from most influential at the top to least influential at the bottom.
The colours represent feature values:
- Red: Higher feature values.
- Blue: Lower feature values.
The horizontal position represents the feature's SHAP contribution:
- Positive SHAP values: Push the model towards a higher predicted default risk.
- Negative SHAP values: Push the model towards a lower predicted default risk.

Key findings
Feature	                    What plot shows
Monthly disposable income - Lower values generally increase predicted default risk, while higher values decrease it.
Debt-to-income ratio - Higher ratios generally increase predicted default risk.
Late payments - More late payments generally increase predicted default risk.
Loan-to-income ratio - Higher ratios generally increase predicted default risk.
Loan term- Shorter repayment periods tend to increase predicted default risk in this model.
Credit history - The presence of past payment delays generally increases predicted default risk.
These findings are useful because they show that the model's predictions are strongly influenced by financial circumstances.
However, SHAP identifies associations within the trained model. It does not establish that these features cause loan defaults.

# Lime applicant explanations
LIME uses development data to understand existing feature distributions.
The held out test dataset is not used for LIME background data and using the original 21 predictive features maintains readable financial values and categorical labels.
The three engineered features will be recalculated to maintain consistency. The saved Gradient Boosting model will be reused without retraining.

LIME requires numerical input when generating explanations. However, several of applicant features contain categorical values, such as employment status, loan purpose and credit history, storing the original cat names means they can be converted back into readable categories after numerical codes before information is given to trained predicition pipeline.
Therefore, I am replacing missing numerical values with medians calculated from the development dataset and also storing these medians in numerical_medians so that they can be reused when preparing individual applicants for LIME.

LIME may generate unrealistic applicant circumstances, such as an unemployed applicant having 60 months in their current job. To partially mitigate this, restrictions were introduced to prevent invalid financial values. However, these restrictions do not guarantee realistic applicant profiles, which may affect the reliability of explanations. Therefore, LIME should be used alongside SHAP to support human judgement rather than provide definitive explanations.

LIME achieved local fidelity scores of 0.4470 and 0.3780 for the lower risk and higher risk applicants. This indicates that LIME only partially approximates the behaviour of the gradient boosting model. Although prediction consistency was confirmed, the explanations should be interpreted alongside SHAP to support human review.

I have chosen the same graph dimensions and colours as LIME for SHAP to maintain visual consistency. The SHAP graph will use the original, unrounded contribution values for accuracy.
Both SHAP and LIME will have consistent visual presentation:
Red bars: Contributions towards higher estimated default risk.
Green bars: Contributions towards lower estimated default risk.
Longer bars: Greater contribution magnitude within the respective explanation method.
Vertical reference line: Separates positive and negative contributions.
However SHAP and LIME use different contribution scales, so their numerical values shouldn't be directly compared.

# Lime Stability comparison
I have chosen five random seeds and retained all 30 applicants to provide a broader stability assessment. 
These are experimental choices, not optimised parameters. Alternative B is the better selection.

# Final LIME configuration selection
Following the configuration comparison and stability testing, Alternative B was selected as the final LIME configuration for CreditSense. This configuration uses a kernel width of 1.0, numerical discretisation, 5,000 perturbed samples and 10 explanatory features.

Although Alternative C achieved the highest mean fidelity of 0.6112, Alternative B achieved the lowest mean approximation error of 5.60%, representing a reduction of 66.82% compared to the baseline. Furthermore, Alternative B demonstrated the lowest variation in approximation error across different random seeds.

As CreditSense focuses on individual applicant assessments, greater emphasis was given to the approximation of individual predictions. However, the relatively low mean fidelity of 0.2761 remains a limitation. Therefore, LIME will be used alongside SHAP to support human judgement and/or review rather than provide definitive explanations.

# Plain english explanatiion 
I have retained the three reason limit from existing implementation and introduced grouped categorical SHAP contributions. All 24 features have readable descriptions, while selected features have more detailed conditional wording. 
Grouped SHAP contributions represent associations with the model rather than causal explanations. Missing optional values may still require clearer wording, and the human review and correction instructions describe the suggested procedures rather than implemented application functionality.

Design decision: The simulated notice is my suggested approach to satisfying the assignment requirement while preserving human oversight. It is not a real rejection or approval notice or evidence of regulatory compliance.

# Design constraint
## Recall Floor
The selected design constraint for CreditSense is a minimum recall of 60%. Recall was chosen due to the importance of identifying applicants who are likely to default on their loans, as failing could result in financial losses for MeridianCredit.
However, increasing recall can also increase the number of false positives, which could impact applicants who would actually be able to repay their loans. Therefore, a minimum recall of 60% was chosen to prioritise the identification of potential defaulters but maintain a balance between precision and recall.

The Gradient Boosting model with a classification threshold of 0.35 achieved:
Development recall: 64.85%.
Final test recall: 67.83%.

The model therefore satisfies the chosen recall constraint on both the development and test datasets.
The recall floor was chosen during the final review of the model. The original model and classification threshold selection was based on achieving the highest F1-score across the evaluated configurations.
Although the chosen constraint was satisfied, this does not guarantee that the model would maintain a minimum recall of 60% when working with real world lending data.

# Incorrect prediction  
From the held out data set an incorrectly classified applicant was selected to see the limitations of the final gradient boosting model. The applicant was given a probability of 38.93% which was over the classification thresholf of 35%, however the actual dataset outcome indicated that the applicant didn't default which resulted in a false positive. The SHAP explanation identifified the loan to income and previous payment delays as the main features which contriobuted towards a higher risk prediction even though some features contributed towards reducing the risk, the probability was above threshold. 
LIME had a local fidelity score of 0.1517 which proves that the model behaviour can vary from applicant to applicant regardless of improvements made to configuration of it. This example highlights the importance of human oversight beacause providing an explanation for a prediction doesn't necessarily mean its correct.