# Graduate Admission Prediction

Predicting a student's chance of admission to a master's program from their academic profile, then comparing five regression models on the same data.

## Dataset
`admission_predict.csv` — 500 records, 9 columns: Serial No., GRE Score, TOEFL Score, University Rating, SOP, LOR, CGPA, Research, and the target Chance of Admit (0–1).

The dataset was provided with the course and is not included in this repository; place `admission_predict.csv` in the project folder before running the notebook.

The data is clean: no missing values and no duplicate rows. Serial No. is dropped before training because it is a row index with about 0 correlation to the target.

## Approach
1. Exploratory analysis: distributions of the target and key features, scatter plots of CGPA and GRE against the target, and a correlation heatmap.
2. Preprocessing: split features (X) and target (y), drop Serial No., then an 80/20 train/test split with `random_state=42`. Features are standardized with `StandardScaler` fitted on the training set only, so no test information leaks.
3. Modeling: five regressors — Linear Regression, Decision Tree, Random Forest, SVR and KNN.
4. Evaluation on the 100-row test set with MAE, MSE, RMSE and R².

## Results

| Model | MAE | MSE | RMSE | R2 |
|---|---|---|---|---|
| Linear Regression | 0.0427 | 0.0037 | 0.0609 | 0.8188 |
| Random Forest | 0.0438 | 0.0044 | 0.0662 | 0.7860 |
| KNN | 0.0464 | 0.0045 | 0.0670 | 0.7802 |
| SVR | 0.0564 | 0.0049 | 0.0702 | 0.7589 |
| Decision Tree | 0.0654 | 0.0082 | 0.0906 | 0.5987 |

## Key findings
- CGPA (0.88), GRE Score (0.81) and TOEFL Score (0.79) are the features most correlated with the chance of admission. Correlation does not prove causation.
- Linear Regression scored highest on this split (R2 0.8188, MAE 0.0427), followed by Random Forest and KNN; the single Decision Tree was the weakest.
- The test set is only 100 rows, so the ranking is specific to this split and could shift with a different one.

## How to run
```
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook admission_prediction.ipynb
```
