# Customer Churn Prediction

An end-to-end churn prediction project: EDA, a scikit-learn `Pipeline`, model comparison with proper metrics, and a Streamlit app that returns churn **probabilities**.

## Problem
Predict whether a telecom customer will churn from age, gender, tenure, monthly charges, contract type, internet service and tech support.

## Data
`customer_churn_data.csv`: 1,000 customers, **88.3% churn / 11.7% retained** (heavily imbalanced). The dataset is synthetic: a Random Forest scores ~100%, which means labels follow a simple rule, so results are not evidence of real-world performance.

## Approach
- `InternetService` nulls mean "no internet plan" -> encoded as `None` (not dropped or blanked)
- `TotalCharges` dropped (redundant with tenure x monthly charge)
- One sklearn `Pipeline` (StandardScaler + OneHotEncoder + model), so training and the app share identical preprocessing
- Stratified train/test split + stratified 5-fold CV; `class_weight="balanced"` for the imbalance
- Metrics: ROC-AUC, precision, recall, F1, confusion matrix (accuracy alone is misleading here: always predicting "churn" gets 88.3%)

## Results (5-fold CV on training data)
| Model | Accuracy | ROC-AUC | F1 |
|---|---|---|---|
| Baseline (always churn) | 0.882 | 0.500 | 0.938 |
| Logistic Regression (final) | 0.894 | 0.982 | 0.936 |
| Random Forest | 1.000 | 1.000 | 1.000 (rule-generated labels) |

Hold-out test set (Logistic Regression): ROC-AUC **0.99**, retained-customer recall **1.00** (precision 0.64), churn precision **1.00** (recall 0.93).

**Key drivers (logistic coefficients):** month-to-month contracts and no tech support raise churn most; longer tenure and longer contracts lower it.

## Run it
```bash
pip install -r requirements.txt
python train.py          # trains and writes churn_pipeline.pkl
streamlit run app.py
```

## Files
`train.py` (training + evaluation), `churn_analysis.ipynb` (EDA), `app.py` (Streamlit app), `churn_pipeline.pkl` (saved pipeline)

## Next steps
Test on a real dataset (e.g. IBM Telco), add SHAP explanations, deploy on Streamlit Community Cloud.
