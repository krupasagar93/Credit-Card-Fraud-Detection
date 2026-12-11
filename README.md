# Credit Card Fraud Detection Using Machine Learning

## Project Overview

Developed a machine learning-based Credit Card Fraud Detection system to identify fraudulent transactions in highly imbalanced financial data. The project compares multiple classification and class-imbalance handling techniques and evaluates model performance using Precision, Recall, F1-score, ROC-AUC, and PR-AUC.

The final Random Forest model achieved **99.95% accuracy, 97.10% precision, 70.53% recall, and 81.71% F1-score** on the held-out test dataset.

## Dataset Information

- Original transactions: 284,807
- Duplicate records removed: 1,081
- Final transactions: 283,726
- Input features: 30
- Genuine transactions: 283,253 (99.8333%)
- Fraudulent transactions: 473 (0.1667%)
- Training samples: 226,980
- Testing samples: 56,746
- Train-test split: 80:20
- Random state: 42

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn
- Flask
- Joblib

## Project Workflow

1. Data loading and exploratory data analysis.
2. Missing-value and duplicate-value inspection.
3. Fraud and genuine transaction distribution analysis.
4. Feature selection and stratified train-test splitting.
5. Feature scaling using RobustScaler on Amount and Time.
6. Model development and comparison.
7. Class imbalance handling using class weights, Random Undersampling, and SMOTE.
8. Random Forest model training and evaluation.
9. Classification threshold optimization.
10. Model serialization using Joblib and Flask application integration.

## Models Implemented

1. Logistic Regression (Baseline)
2. Logistic Regression with Class Weights
3. Logistic Regression with Random Undersampling
4. Logistic Regression with SMOTE
5. Random Forest with Class Weights

## Model Performance Comparison

| Model | Precision | Recall | F1-score | PR-AUC |
|---|---:|---:|---:|---:|
| Baseline Logistic Regression | 86.15% | 58.95% | 70.00% | 0.6951 |
| Class Weight | 5.62% | 87.37% | 10.57% | 0.6719 |
| Undersampling | 5.08% | 87.37% | 9.60% | 0.6004 |
| SMOTE | 5.37% | 87.37% | 10.12% | 0.6729 |
| Random Forest | 97.10% | 70.53% | 81.71% | 0.7960 |

## Final Random Forest Model Results

- Accuracy: 99.9471%
- Precision: 97.1014%
- Recall: 70.5263%
- F1-score: 81.7073%
- ROC-AUC: 0.9246
- PR-AUC: 0.7960

### Confusion Matrix

| Actual / Predicted | Genuine | Fraud |
|---|---:|---:|
| Genuine | 56,649 | 2 |
| Fraud | 28 | 67 |

The model correctly identified 67 fraudulent transactions out of 95 fraud cases in the test dataset.

## Classification Threshold Optimization

Evaluated Random Forest prediction thresholds from 0.1 to 0.5.

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.1 | 87.36% | 80.00% | 83.52% |
| 0.2 | 91.36% | 77.89% | 84.09% |
| 0.3 | 94.59% | 73.68% | 82.84% |
| 0.4 | 95.83% | 72.63% | 82.63% |
| 0.5 | 97.10% | 70.53% | 81.71% |

The 0.2 threshold achieved the highest F1-score in the tested configurations, demonstrating the trade-off between fraud detection and false-positive predictions.

## Visualizations

- Genuine vs. fraudulent transaction distribution
- Transaction amount distribution
- Transaction time distribution
- Confusion matrix
- ROC-AUC curve
- Precision-Recall curve
- Classification threshold comparison

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Credit-Card-Fraud-Detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Flask application

```bash
python app.py
```

### 4. Open in browser

```text
http://127.0.0.1:5000
```

## Model Files

The project uses Joblib to save the trained Random Forest model and RobustScaler.

- fraud_detection_model.pkl
- robust_scaler.pkl

The scaler is used to transform transaction Amount and Time features before prediction.

## Key Learning Outcomes

- Handling highly imbalanced classification datasets.
- Understanding Precision, Recall, F1-score, ROC-AUC, and PR-AUC.
- Comparing different machine learning algorithms.
- Applying SMOTE and Random Undersampling.
- Optimizing classification thresholds.
- Saving trained models and integrating them into a Flask application.

## Conclusion

The Random Forest model achieved the strongest overall performance among the evaluated models at the default classification threshold, with 97.10% precision and 81.71% F1-score. Threshold analysis further improved the F1-score to 84.09% at a threshold of 0.2.

**Project Type:** Machine Learning | Classification | Financial Fraud Detection

**Status:** Model development and evaluation completed.
