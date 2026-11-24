# Multi-Class Lung Disease Classification

Predicting one of five classes (Healthy, Asthma, COPD, Pneumonia, Lung Cancer) from tabular records, comparing six scikit-learn classifiers and explaining the chosen model with SHAP.

## Data

- `lung_disease_v1.csv`: 12,000 records, 33 columns, no missing values. The file's original source is not documented, so it is not included in this repository.
- Classes: Healthy 4,243 · COPD 2,147 · Asthma 1,968 · Pneumonia 1,861 · Lung Cancer 1,781.

## Method

1. Exploration: distributions, IQR outliers, class-wise means, correlations.
2. Encoding: one-hot for nominal fields, ordinal for severity, label encoding for the target.
3. Stratified 80/20 train/test split; `StandardScaler` fitted on the training set only.
4. Six classifiers with default settings: Logistic Regression, SVM, Decision Tree, Random Forest, KNN, Gradient Boosting.
5. Tuning for the top two models with 5-fold cross-validation on the training set, scored by weighted F1: `RandomizedSearchCV` for Random Forest, `GridSearchCV` for Logistic Regression.
6. Evaluation: confusion matrices, one-vs-rest ROC curves with macro and micro averages, SHAP on Random Forest.

## Results (test set, 2,400 records)

| Model | Accuracy | Weighted F1 |
|---|---|---|
| Logistic Regression | 0.941 | 0.940 |
| Random Forest | 0.941 | 0.940 |
| SVM | 0.938 | 0.938 |
| Gradient Boosting | 0.937 | 0.936 |
| Decision Tree | 0.893 | 0.893 |
| KNN | 0.855 | 0.851 |

- Tuning did not help: both tuned models scored slightly lower on the test set, so the default Random Forest was kept for the final analysis.
- Random Forest ROC-AUC: 0.992 macro average, 0.995 micro average.
- Asthma was the hardest class (F1 0.84 with Logistic Regression); the other four were between 0.94 and 0.98.
- Top SHAP features: severity, pack-years, a normal chest X-ray, CRP and CT nodule size.

## Limits

- Some fields nearly give away the label. Chest X-ray findings are class-specific in this data (consolidation appears only in pneumonia, mass/nodule only in lung cancer), and severity is always "Mild/None" for healthy records. Severity is also the top SHAP feature. These scores say nothing about performance on real clinical data.
- The tuned and default models were compared on the test set, so the reported scores are not fully unseen; there is no separate validation set.
- One train/test split, no confidence intervals.

## Notebook

`lung_disease_classification.ipynb`. The data file is not included, so the notebook cannot be rerun from this repository; the saved cell outputs show the results.

Libraries: pandas, NumPy, scikit-learn, matplotlib, seaborn, SHAP.
