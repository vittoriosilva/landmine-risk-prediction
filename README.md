# Landmine Risk Prediction under Spatial Cross-Validation

Do oversampling and hyperparameter tuning improve landmine prediction on heavily imbalanced geospatial data?

Group exam project, Machine Learning and Deep Learning, MSc in Business Administration and Data Science, Copenhagen Business School (Spring 2026).

## Problem and data
- Binary classification of 500 x 500 m grid cells in Antioquia, Colombia
- 26,761 cells, 430 positives (1.61%), 63 features, 15 municipalities
- Data: [RELand landmine detection dataset](https://huggingface.co/datasets/mdulcer10/landmine-detection) (Dulce Rubio et al., 2023), downloaded by the notebook and not stored here

## Method
- Leave-One-Group-Out cross-validation: each municipality is the test set once
- Hyperparameter tuning on 14 municipalities (the largest, Sonsón, excluded)
- Logistic Regression, SVM and MLP, with XGBoost as baseline
- Class weighting, SMOTE and ADASYN

## Selected results (mean over 15 folds)
| Model | ROC-AUC | PR-AUC | Recall |
|---|---|---|---|
| Logistic Regression, tuned | 0.850 | 0.209 | 0.687 |
| SVM, tuned | 0.830 | 0.183 | 0.553 |
| XGBoost, default | 0.806 | 0.194 | 0.090 |
| MLP, tuned and balanced | 0.803 | 0.134 | 0.303 |

- Tuned Logistic Regression had the highest ROC-AUC among our models.
- SMOTE and ADASYN did not consistently improve ROC-AUC.
- The RELand paper reports higher ROC-AUC for its Logistic Regression (0.865) and MLP (0.893). Its public code appears to select the MLP checkpoint on the held-out municipality, which may explain part of the MLP gap.

## Limitations
- Precision is low (about 0.06 for tuned Logistic Regression), so there are many false alarms.
- Performance varies widely across municipalities.
- The tuning municipalities are reused as test folds, so tuned scores may be optimistic (no nested cross-validation).
- This is a course project, not a tool for operational demining decisions.

## My contribution
I was responsible for the Logistic Regression module: spatial grid search (best: C = 0.01, L1 penalty), class weighting and resampling experiments. All authors contributed to the report.

As disclosed in the project report, LLM tools assisted with parts of the code, which we reviewed, tested and modified.

## Run
```bash
pip install -r requirements.txt
jupyter notebook landmine_prediction.ipynb
```
Jupyter must be installed. SVM and MLP training take considerably longer than the other models.

## Authors and credits
Jaroslav Denemark, Christos Galanos, Jan Guzik, Vittorio Silva.

The MLP architecture was reconstructed from [annawangkkk/Landmine-risk-prediction](https://github.com/annawangkkk/Landmine-risk-prediction).
