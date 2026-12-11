# CreditSense – Model Card
This file will entatil details about how the model was developed, how well it can perform, it's limitations and will show how explanability, fairness and responsible AI were taken into consideration.

# 1. Model Overview
*Model name*: CreditSense Loan Default Prediction Model  
*Model type*: Gradient Boosting Classifier  
*Project*: COM300 Applied Artificial Intelligence  
*Classification threshold*: 0.35

The CreditSense model was created to predict the likelihood of a person defaulting on a loan over a 24-month period. It takes into account an applicant's financial status and credit past to identify patterns relating to loan defaulting. 
The model makes an estimated probability of loan default between 0 and 1. This probability is compared against the selected classification threshold to determine if an applicant is classified as lower or higher risk.
The model is suppposed to aid decision makers in choosing how to treat an applicant, not replace humans by automatically processing their applications, and people would be expected to check the decisions made by the model.

# 2. Intended Use
The model has been designed to:
- calculate the probability of loan defaulting within 24 months;
- flag those applications which might need closer attention or reassessment;
- give a clear explanation of the model prediction for each individual case;
- show the value of applying machine learning techniques in making financial decisions. 

The model should not be considered as final lending decisions by itself and it definitely needs further human consideration or approval.

# 3. Dataset
The project employs a synthetic dataset which includes a total of 6,000 loan applications. 

In this case, it should predict the variable "default_within_24m" whose values can either be: 
- 0: no default occurred during the observation window of 24 months; or 
- 1: a default was recorded within the 24 month period.
The complete dataset was split into:
- a development (training and validation) set of 5100 applications, that equals 85% of the dataset; and 
- a test set of 900 applications which comprise 15% of the dataset.

While developing the models only the development set was used.
The data in the test set remained unseen until the models were assessed in the final stage.

# 4. Input Features
The model uses 21 predictive attributes, i.e.,
- age of applicant and the number of dependents;
- employment status and tenure in current employment;
- annual income and monthly expenses;
- current debt and credit commitment;
- historical record with delayed payments and credit;
- information related to the applicant's savings and current accounts;
- desired amount of loan, period of repayment and loan use;
- application history.

As a result, three financial variables have been also formed:
Debt-to-income ratio: existing debts divided by annual income;
Disposable monthly income: annual income divided by 12 and subtracting monthly expenses;
Loan-to-income ratio: requested loan amount divided by income.

This resulted in a total of 24 predictive variables prior to preprocessing.

Chose not to include the following variables in training of the model in order to avoid bias:
- sex;
- marital status;
- residence;
- housing.
The selection of these variables to exclude from the analysis and training process did not necessarily mean that model was not biased, but it is possible that other variables were proxy for those listed above.

Missing numerical values were handled using median imputation and structural zero values that were associated with applicants without savings accounts were preserved. One-hot encoding was used to convert categorical variables into numerical format, and standardisation was applied to numerical features. Preprocessing parameters were put in place using the relevant training data to minimise risk of data leakage.

# 5. Model Development
Three machine learning algorithms were compared:
1. Logistic regression 
2. Random forest
3. Gradient boosting 

Five-fold stratified cross-validation was conducted on the development dataset. Models were compared based on metrics of accuracy, precision, recall, F1 score, ROC-AUC, and average precision. Classification thresholds were compared, as well as class weighting approaches for logistic regression and random forest. 
Gradient boosting was selected because it performed best in terms of balance during the development phase.
During the development, a classification threshold of 0.35 was selected.

Gradient Boosting with a classification threshold of 0.35 achieved the highest mean F1-score of 63.35% across configurations investigated in the combined model comparison. Although higher thresholds achieved slightly better accuracy, the selected threshold improved the identification of applicants who defaulted and maintaineed a balance between precision and recall.

A minimum recall requirement of 60% was established as a performance constraint due to the financial concerns of failing to identify applicants who may default. The selected model achieved a mean recall of 64.85% during the combined cross validation comparison and 67.83% on the held out test dataset. However, this constraint was established after model selection rather than before experimentation of configurations.

# 6. Final Model Performance
The Gradient Boosting model chosen was trained using the 5,100 development applications and tested using the 900 untouched test applications.
Accuracy - 80.3% 
Precision - 60.2% 
Recall - 67.8% 
F1 -score - 63.8%
ROC-AUC - 0.841 
Average Precision - 0.676 

The *confusion matrix* is outlined below:
Outcome     predicted no default   predicted default
No default: 567 (True negative),  103 (False positive)
Default:     74 (False negative), 156 (True positive)

Out of the 900 test applications, the model was able to correctly identofyy 723 applications. However, it made 103 false positives which indicates applicants that were wrongly flagged and 74 false negatives which indicates applicants defaulted even though the model predicted them not to. These errors demonstrate why predictions should serve as support for human judgment, rather than be the final determinant of the lending decision.

# 7. Explainability
Two approaches of explainable AI were employed.

*SHAP*
The approach was used to study the effect of features in the model and to provide explanations of individual predictions, but does not necessarilty show how features will affect loan defaults.
The findings showed the influence of characteristics connected with financial data such as monthly disposable income, debt to income ratio and loan length.
Individual SHAP explanations were provided for both, lower risk and higher risk applicants.

*LIME*
With the help of this approach it was possible to provide an explanation from the models prediction for an individual loan applicant.
The improved LIME uses the initial applicant data and the information about financial values and categories in the form of readable text.
Explanations based on the LIME approach were provided for the both categories of applicants lower risk and higher risk.
LIME was evaluated further in order to improve the reliability of individual explanations. Four configurations were tested across 30 applicants, followed by a stability assessment using five different random seeds which resulted in a total of 600 explanations during the stability assessment. The final configuration used a kernel width of 1.0, discretisation of continuous variables, 5,000 samples, 10 explanatory features and a fixed random seed of 42. Compared to the baseline configuration, the chosen configuration reduced the mean approximation error from 0.1688 to 0.0560 during the stability assessment, representing a decrease of approximately 66.82%. However, the mean local fidelity score stayed quite low at 0.2761, which means that limitations associated with the local approximation are still present in the model.

Plain english explanations were also implemented using SHAP contributions to show the assessment outcome, influential factors and opportunities to request corrections or human review. A notice was written for applicants classified as higher risk, demonstrating how an unfavourable assessment could be communicated.

SHAP and LIME can reveal different sets of important features for a particular case because of different approaches and representations of features used in their explanation algorithms. Therefore, SHAP and LIME provide just a rough interpretation of the black box models work, not the cause and effect relationship between certain factors and the outcome.

# 8. Fairness and Bias
Fairness checks were performed using out-of-fold predictions in the development dataset.
The checks considered the predictive models across the following categories:
- Sex
- Marital status
- Residency status
- Housing status

For all these the following metrics were considered:
Higher risk prediction rate: percentage of applicants in each group that were predicted to be higher risk
False positive rate: percentage of non-defaulters predicted to be higher risk
False negative rate: percentage of defaulters predicted to be lower risk

There were notable differences in the predictive performance of each group. The highest differences were found in housing status - including a false positive rate gap of approximately 21.09 percent points and a false negative rate gap of approximately 43.32 percent points.
This requires further research before the model is considered for deployment. This does not prove the model is discriminatory or that there are causes for the observed differences. Furthermore, some groups contain notably fewer applicants which may result in less reliable rates.

# 9. Limitations
The model has numerous limitations.
Synthetic data: The dataset is not necessarily representative of all the complexities involved in actual real world lending processes.
Prediction errors: The model may be wrong in its classification of applicants so there is a risk of creating both financial and ethical problems.
Fairness issues: The model has a noticeable difference in error rates among different demographic groups.
Probability interpretation: The probabilities generated are not verified as accurate rates of defaults due to lack of calibration of the probabilities.
Explainability limitations: The SHAP and the LIME techniques have limited capabilities when it comes to explaining how the model is performing as it does not establish causal relationships.
Financial assumptions: The model uses the division of an applicant's annual income by 12 and subtracting monthly expenses to find their average monthly disposable income, however it does not acccount for tax or other deductions.
Generalisation: Performance of the model on synthetic data may not correspond to performance on real-life applicants.
LIME reliability: Despite improvements to its configuration, LIME can produce explanations with low local fidelity and generate unrealistic variations of applicant circumstances. Therefore, its explanations should be interpreted alongside SHAP rather than independently.

# 10. Responsible AI Considerations
The following responsible AI practices were implemented during the project:
- Excluding particular demographic factors from the models predictive inputs.
- Assessing if there is differences in prediction rates or error rates across demographic groups.
- Providing explanations for selected individual predictions using SHAP and LIME.
- Keeping the held out test dataset separate from model training, cross validation and model selection.
- Disclosing false positives and false negatives.
- Providing cautionary warnings about uncertainty levels for predicted scores.
- Advising human review rather than automatic lending decisions.

Additional efforts would be needed before deployment to verify the protection of personal data and compliance with ethical and regulatory requirements relating to fairness, accountability and security.

# 11. Financial Conduct Authority
As CreditSense was developed in a UK lending scenario, the Financial Conduct Authority (FCA) requirements need to be taken into consideration. This requires lenders to carry out reasonable credit worth assessments which considers both risks like credit to the lender and the affordability to the applicant. 
Though CreditSense takes into consideration the applicants financial circumstances like credit history the prediction of likelihood of loan default doesn't ncessarility decide if an applicant can afford the loan. The FCA consumer duty also requires financial organisations to put the customers needs first and CreditSense model suppports this through the use of explaninable AI, plain englidh explanations, fairness assessments and recommendations for human review. However, the differences in error rates across demographic groups, prediction errors and limitations would require further investigation before deployment. In conclusion, although this model demonstrates practices which support regulatory compliance, it must be further evaluated to ensure its fully compliant with FCA requirement. 

# 12. General Data Protection Regulation and Data Protection Act 2018 
As CreditSense gathers information to assess an applicants risk of loan default GDPR and DPA need to be considered when handling data.  
Data minimisation was taken into consideration as columns such as application ID, sex and others were excludded from predictive inputs. The model also supports transparency through the implementation of SHAP, LIME and plain english explanations to allow applicants to understand the factors that contributed to the assessment. Furthermore, applicants are advised that corrections can be made if the information is incorrect and that the application cen be reviewed by a specialist if they believe the decision to be incorrect. 

The model CreditSense would require additional measures for real appplicant information to be proccessed. This can include establishing a lawful basis for processing, implementing appropriate security measures, specifying data retention periods and assessing the data protection impact. The model was designed to support human judgement rather than replacing it, which means human oversight needs to be implemented befote the model can be used in real world deployment and decision. Therefore, while the model meets some criterias for GDPR and DPA, it would need to be thoroughly checked and altered if it was deployed in a real world scenario. 

# 13. EU AI Act 
AI systems used to evaluate credit worthiness of applicants or estabish their creditscore are usually classified as high risk AI systems due to the potential impact on indiciaduals and their access to financial services, this means that if CreditSense was deployed within the scope of this act for its purpose of lending assessments it would be classified as high risk. 

Multipl requirements associated with high risk AI systems were taken into consideration during the development of CreditSense such as risk management, data governance, technical documentation, transparency, human oversight and model reliability. Transparency was demonstrated through the implementation of SHAP, LIIME and plain english explanations and model reliability was assessed through cross validatiion, held out testing and functional testing. Furthermore, fairness assements were carried out to identify potential diffrences across demographic groups. However the differences in error rates across demographic groups and absence of human oversight can limit the suitability of CreditSense for real world deployment.The EU AI act provides a regulatory framework against which the developed model can be evaluated. However, other measures would need to be implemented to fully be compliant with the associated high risks of AI systems. 

# 14. Equity Act 2010 and algorithmic discrimination
CreditSense was developed to assess an applicants risk of loan default, the Equity Act needed to be taken into consideration due to potential risk of algorithmic discrimination. 

During the development of the model, selected demographic variables including sex, marital status, residency status and housing status were exclud4ed from predictive inputs in order to try to reduce the risk of bias, however, excluduing these doesn't necessarily remove discrimination as other variables could indirectly represent (proxy) or relate with demographic characteristics. 

Fairness assessments were carried out by comparing fasle positive and false negative rates across demographic groups. The biggest differences were identified within housing status with a false positive gap of 21.09% point and a false negative gap of 43.32% points. These differences don't necessarility mean discrimination, but they highlight potential fairness concerns which would require further investigation before real world deployment. Furthermore, age was kept as a predictive variable despite being a protected characteristic under the Equality Act 2010. Although age validation was implemented to ensure applicants are at least 18 years old this does not necessarily justify using age as a predictor of loan default risk. Therefore, its use would require further assessment and justification.So although the measures implemented prove awareness of algorithmic bias and discrimination, further fairness assessments would be required before CreditSense can be suitable for real worl deployment.

# 15. Model Monitoring and Maintenance
If CreditSense was deployed in a real world lending scenario, ongoing monitoring would be essential to ensure the model continues to be reliable and valid for its intended purpose.

Key aspects that are to be addressed include:
Model performance: Monitor and check values related to the accuracy, precision, recall, F1 and ROC-AUC to see what results you have, when the repayment status of applicants has been confirmed. 
Data drift: The evolution of applicants financial status, which involves things such as annual income, debt, expenses, etc., should be observed as well in terms of reliability and correctness of future predictions. 
Prediction drift: The ratio of applicants assigned to the high and low risk categories is to be considered and checked if changes to the ratio can be justified. Fairness: Discrepancies in the number of predictions, false positive, or false negative rates when compared with demographics should be looked into so that disparities remain unchanged or get resolved. 
Explainability: SHAP and LIME features should be checked as they need explanation to the end users. Model maintenance: Model and its classification threshold can be changed if its performance has deteriorated. 
Accountability: Make sure that the model itself, its version, and every modification made to the model is recorded to ensure accountability.

Because CreditSense is a prototype that uses synthetic data, long term monitoring was not possible. Consequently, these are proposed monitoring activities that should be implemented and tested before this model could be deemed appropriate for deployment in a real world context.

# 16. Recommended Future Improvements
Ways to improve in the future include:
- Evaluating model with representative real world lending data.
- Analysing and investigating the causes behind differences in performance across demographics.
- Evaluating and improving the probability calibration in the model where necessary.
- Observing performance over time for possible changes in applicant behaviour.
- Implement monitoring and audit procedures to support accoutability.
- Additional testing and evaluation with financial and lending professionals.

# 17. Conclusion
The CreditSense project shows an example of how gradient boosting can be deployed to predict loan default risk, and therefore aid in lending decisions. 
The chosen model obtained an F1-score of 63.8% and ROC-AUC of 0.841 using an unseen test set.
Using SHAP and LIME helped in order to enhance interpretability, while the analysis of fairness found demographic differences that requires further investigation.
Although the model performs quite well in terms of predictive performance, it is still limitated from certain constraints and must be considered a decision support prototype, not a fully automated lending system.