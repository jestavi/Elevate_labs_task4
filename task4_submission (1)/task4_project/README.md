# Task 4 - Logistic Regression (Binary Classification)

This repository contains a ready-to-run implementation for the assignment described in the uploaded PDF (Task 4).

## What is included
- `task4_logistic_regression.py` : Main script that runs the entire pipeline (load dataset, preprocess, train-test split, standardize, train Logistic Regression, evaluate and save results).
- `dataset/` : Place to put your dataset CSV. If you uploaded a dataset in `archive.zip`, it has been extracted here (if present).
- `results/` : Output folder where plots and reports will be stored after running the script.
- `requirements.txt` : Python dependencies.
- `README.md` : This file.

## How to run
1. Make sure you have Python 3.8+ installed.
2. (Optional) Create a virtual environment.
3. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
4. Put your dataset CSV in the `dataset/` folder (if not already present). The script will try to auto-detect a binary target column named `target`, `label`, `class`, `diagnosis`, `Outcome`, or `y`. If no CSV is found, it uses sklearn's breast cancer dataset as a fallback.
5. Run the script:
   ```bash
   python task4_logistic_regression.py
   ```
6. Check `results/` for outputs: `confusion_matrix.png`, `roc_curve.png`, `classification_report.txt`, `model_coefficients.json`, `threshold_tuning.txt`.

## Interview Questions (brief answers)
1. **How does logistic regression differ from linear regression?**

   Logistic regression predicts probabilities for classification using the logistic (sigmoid) function; linear regression predicts continuous numeric values and can output values beyond [0,1].

2. **What is the sigmoid function?**

   Sigmoid: σ(z) = 1 / (1 + exp(-z)). It maps real-valued inputs to (0,1), useful for probabilities.

3. **What is precision vs recall?**

   Precision = TP / (TP + FP). Recall = TP / (TP + FN).

4. **What is the ROC-AUC curve?**

   ROC plots TPR vs FPR across thresholds; AUC summarizes overall discrimination ability (1.0 is perfect, 0.5 is random).

5. **What is the confusion matrix?**

   A 2x2 table showing TP, FP, FN, TN counts for binary classification.

6. **What happens if classes are imbalanced?**

   Metrics like accuracy can be misleading; use precision/recall, ROC-AUC, or resampling/weighting.

7. **How do you choose the threshold?**

   Choose based on business cost of FP vs FN, or optimize F1/precision/recall tradeoff.

8. **Can logistic regression be used for multi-class problems?**

   Yes — via one-vs-rest or multinomial logistic regression.

