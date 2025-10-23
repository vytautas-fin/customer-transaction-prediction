# Santander Customer Transaction Prediction
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Machine learning](https://img.shields.io/badge/Machine_Learning-0078D4?style=for-the-badge)
![Classification](https://img.shields.io/badge/Classification-BEB7A4?style=for-the-badge)

### Can we identify a customer who will make a transaction? Let's dive in!

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [Why This Matters](#-why-this-matters)
3. [Dataset Information](#-dataset-information)
4. [Key Insights from EDA](#-key-insights-from-eda)
5. [Modeling Process](#-modeling-process)
6. [Results & Key Learnings](#-results--key-learnings)
7. [Conclusion](#-conclusion)


### 🔗 Quick Links
📓 **[Full Code in Jupyter Notebook](customer-transaction-prediction.ipynb)**

## 🏦 Project Overview

This project tackles a critical business challenge for Santander Bank: **predicting which customers will make a specific transaction in the future**. Using machine learning to solve this binary classification problem enables the bank to better serve customers and optimize their financial services.

> **What is a transaction?**
> 
> A transaction is a **specific, high-value conversion event** that the business want to promote. In the context of Santander Bank, a transaction could represent:
> - **Purchasing a new product**: Applying for and getting a new loan, opening a new credit card, or buying an investment product.
> - **Subscribing to a new service**: Enrolling in a wealth management program or a premium account tier.
> - **A significant account action**: Making a large, first-time deposit into a new savings or investment account.

## 🎯 Why This Matters

### Business Impact
- **Customer Experience**: Proactively identify customers who might benefit from specific financial products or services.
- **Resource Optimization**: Focus marketing and customer service efforts on high-probability prospects.
- **Risk Management**: Better understand customer behavior patterns to make informed business decisions.
- **Revenue Growth**: Increase conversion rates by targeting the right customers at the right time.

### Real-World Applications
The model architecture and binary classification techniques can help answer crucial business questions:
- 🤝 **Customer Satisfaction**: Is a customer likely to be satisfied with our services?
- 🛒 **Product Adoption**: Will a customer purchase this financial product?
- 💰 **Credit Assessment**: Can a customer reliably pay back this loan?
- 📈 **Transaction Behavior**: Which customers will engage in future transactions?
  
## 📊 Dataset Information

### Data Overview
- **Training samples**: 200,000
- **Testing samples**: 200,000
- **Features**: 200 anonymized variables (var_0 to var_199)
- **Target**: Binary classification (transaction/no transaction)

### Data Source
[Kaggle competition](https://www.kaggle.com/competitions/santander-customer-transaction-prediction)

## 🔍 Key Insights from EDA
### Critical Findings
- All encoded features are numerical.
- High cardinality indicates that all features are continious numerical.

### Class Distribution
- Class distribution (target variable) is highly unbalanced. Majority class is 0 (no transaction).
- Accuracy can be misleading - a model predicting all 0s would get ~90% accuracy.
- Need to focus on precision, recall, F1-score for the minority class.
- ROC-AUC will be a better evaluation metric than accuracy.
  
![Class Distribution](misc/images/1-class-imbalance.png)

### Feature Distribution
- The mean distribution of features are roughly normally distributed, centered around 10. Since they are not centered at 0 this confirms that despite being "encoded," still retain varied scales and offsets. This reinforces the **need for feature scaling** for algorithms sensitive to input magnitude.
- Standard deviation: this distribution is a strong indicator that features have vastly different spreads (variabilities). Some features are very tightly clustered around their mean, while others are much more spread out. This visual is a direct and powerful justification for applying **feature scaling** (e.g., StandardScaler)
- Most features appear to be relatively symmetrically distributed based on the skewness plot.
- Most features have lighter tails (fewer extreme values/outliers) than a normal distribution, as indicated by the negative-shifted kurtosis distribution.
- **Log transformations** (or other power transformations) might still be beneficial for individual features that show significant skewness, even if the overall distribution of skewness is centered around zero.
  
![Feature Distribution](misc/images/2-feature-distribution.png)

### Correlation analysis

Due to the share amount of features, it becomes to do visual inspection. For the purposes of understanding correlations - a summary table was create. Here we can see the descriptive statistics about dataset correlations.

| **Statistic** | **Value** |
|---------------|-----------|
| **Count** | 19900 |
| **Mean** | 0.002177 |
| **Std** | 0.001648 |
| **Min** | 1.49E-09 |
| **25%** | 0.000863 |
| **50%** | 0.001829 |
| **75%** | 0.003132 |
| **Max** | 0.01097 |
| **Median** | 0.001829 |
| **Skew** | 0.978103 |
| **Kurtosis** | 0.75493 |
| **Proportion above 0.7** | 0 |
| **Proportion below 0.3** | 1 |

- **Extremely Low Linear Multicollinearity**: The most significant implication is that features exhibit extremely low linear correlation with each other. This is quite unusual for a dataset with 200 features, especially in financial contexts where features are often highly dependent.
  - **Advantage**: This is generally a good thing for your models. Low multicollinearity means that each feature likely contributes unique linear information to the model, and there's less risk of unstable coefficients (for linear models) or redundant computations.
  - **No Linear Feature Reduction Needed**: You won't need to perform aggressive feature selection strategies based on pairwise linear correlation (e.g., dropping highly correlated features) because none exist above even a very low threshold.

- **No Need for Decorrelation Techniques**: Techniques like Variance Inflation Factor (VIF) analysis or Principal Component Analysis (PCA) used specifically for multicollinearity reduction might not be necessary, at least not for addressing linear dependencies. PCA could still be used for dimensionality reduction if training time or memory are concerns, but not primarily to tackle multicollinearity.
  
- **Potential for Non-Linear Relationships**: While linear correlations are extremely low, this does not mean there are no relationships between features. It's possible that:
  - Non-linear relationships exist that Pearson correlation (which measures linear association) doesn't capture.
  - The encoding process specifically aimed to decorrelate the features linearly.

**In summary**, this correlation analysis is a positive finding, suggesting a "cleaner" feature space in terms of linear dependencies than one might typically expect. We can proceed with confidence that strong linear multicollinearity is not a major issue here.

## 🔬 Modeling process

The goal of the modeling phase was to accurately predict which customers are likely to make a purchase. 
The process was structured into three key stages: 
- model selection
- training
- evaluation

### Model selection

A LightGBM (Light Gradient Boosting Machine) model was selected for this task. LightGBM is a high-performance gradient boosting framework that is well-suited for tabular data due to its speed, efficiency, and predictive power.

| Feature | Simple Explanation | Benefit |
| :--- | :--- | :--- |
| **Gradient Boosting** | A team of models where each new model corrects the last one's mistakes. | High Accuracy |
| **Leaf-wise Growth** | Focuses on the most promising parts of the decision tree first. | Speed |
| **GOSS** | Pays more attention to the data points it gets wrong. | Speed & Efficiency |
| **EFB** | Combines sparse features to reduce complexity. | Efficiency |

### Training & Optimization Workflow

The model was developed in two stages to ensure a systematic approach to improving performance:

**A. Baseline Model**
First, an initial LightGBM model was trained using default parameters. This step served two purposes:
1) To establish a baseline performance metric.

2) To verify that the entire data pipeline was functioning correctly.
  
**B. Hyperparameter Optimization**

Next, to improve upon the baseline, a hyperparameter tuning process was conducted using RandomizedSearchCV. This process systematically searched for the optimal combination of model parameters (such as learning_rate, n_estimators, and max_depth).

### Evaluation
The final, optimized model was evaluated on a validation set. The primary metric used to measure performance was ROC-AUC. Threshold optimized to maximize F-1 score.

Here is a summary of model performance metrics:

| **Metric** | **LightGBM base model** | **LightGBM base model** | **LightGBM tuned** | **LightGBM tuned (adj. threshold)** |
|------------|-------------------------|-------------------------|--------------------|------------------------------------|
| **Tested on** | OOF 5-fold CV using Train data | Validation set | Validation set | Validation set |
| **Threshold** | 0.5 | 0.5 | 0.5 | **0.67** |
| **Accuracy** | **0.914** | 0.913 | 0.854 | 0.909 |
| **Precision** | 0.872 | **0.879** | 0.385 | 0.547 |
| **Recall** | 0.17 | 0.157 | **0.754** | 0.575 |
| **Specificity** | 0.997 | **0.998** | 0.866 | 0.947 |
| **F1-Score** | 0.285 | 0.267 | 0.51 | **0.561** |
| **ROC-AUC** | 0.886 | 0.887 | **0.895** | **0.895** |
| **PR-AUC** | 0.579 | 0.578 | **0.598** | **0.598** |


**Models 1 & 2: LightGBM v1 (Baseline)**

These models are a classic example of why accuracy is a misleading metric on imbalanced data. An accuracy of ~91% looks good, but the extremely low Recall (0.17 and 0.157) tells the real story.
- Diagnosis: These models are "lazy." They achieve high accuracy by mostly predicting the majority class (0, no transaction). They are terrible at their actual job: identifying the rare positive class (1, transaction).
- Analogy: This is like a smoke detector that is silent 99.9% of the time. It's technically "accurate" because there usually isn't a fire, but it fails completely at its one important task.

**Model 3: LightGBM Tuned (Default Threshold 0.5)**
The hyperparameter tuning was a huge success. We can see this in the massive jump in Recall (from ~0.16 to 0.754). The model is now excellent at finding potential positive cases.
- Diagnosis: The model is now very sensitive, but a bit too eager. Its low Precision (0.385) means that while it finds most of the true transactions, it also creates a lot of false alarms.
- Analogy: This is a smoke detector that now goes off every time you make toast. It's effective at detecting smoke (high Recall), but it's not very reliable (low Precision).

**Model 4: LightGBM Tuned (Optimal Threshold 0.67)**
This is where everything comes together. By moving the decision threshold from 0.5 to 0.67, we found the "sweet spot."
- Diagnosis: We have created a smart, balanced model. Traded a bit of Recall (down from 0.754 to 0.575) for a huge gain in Precision (up from 0.385 to 0.547). The result is the highest F1-Score (0.561), which confirms this is the best balance between finding the positive class and being correct when you do.
- Analogy: This is a properly calibrated smoke detector. It reliably alerts you to a real fire while successfully ignoring the toast.

### Confusion matrix

The final model still appears to be extremely conservative - it has very high specificity (94.7% correctly identifying negatives) but relatively low sensitivity (57.5% correctly identifying positives).

![confusion](misc/images/confusion-matrix.png)

### ROC curve

Set threshold (0.67) was based on maximizing F-1 score. F-1 score provides the balance between precision and recall. Youndens optimal threshold (0.42) would maximize overall classification accuracy. 

![roc](misc/images/roc-curve.png)

### Precision-recall curve

We can see that model is successfully learning meaningful patterns in a challenging, highly imbalanced dataset. The 6x improvement over random baseline is substantial.

![pr-recall](misc/images/precision-recall-curve.png)

## 💡 Results & Key Learnings

The final model achieved a leaderboard score of **0.765**. This was a significant drop from the internal validation score of **~0.895**, providing a critical learning opportunity about the model's generalization capabilities.

### Diagnosing the Score Discrepancy

The performance drop points to two likely causes: a** data distribution mismatch** between the training and test sets, and **overfitting** during the hyperparameter tuning phase

* **The Cause:** Our validation set was created by splitting the training data, so it shared the same statistical properties. This gave the model an "easy" test that didn't prepare it for the true challenge.
* **Analogy:** We trained our model on photos from a calm, clear lake (our training data) and achieved a high score. However, the final test was on photos from a murky, fast-flowing river (the leaderboard data), where the environment had changed.

**Overfitting** issue: Hyperparameter tuning process is designed to find the model that performs best on our validation set. It's possible to "over-tune" the model, making it so specialized to our specific validation data that it loses its ability to generalize to any other unseen data.

The 0.895 score was real, but it was the score for a model that had adapted to that one specific slice of data.

### 🚀 Future Work & Improvements

Based on this analysis, the next steps to improve the model's robustness would be:

1.  **Implement Cross-Validation:** Use a more robust validation strategy like k-fold cross-validation to get a more stable and realistic performance estimate before submitting.
2.  **Simplify the Model:** Reduce model complexity (e.g., limit tree depth, add regularization) to decrease the risk of overfitting to the training data.
3.  **Address Data Drift:** Employ techniques like data augmentation or different feature engineering to help the model generalize better to unseen data distributions.
4.  **Introduce a Business-Centric Cost Function**: The current model was optimized using a statistical metric (like AUC, F1-Score). A key enhancement would be to implement a custom cost function. In a real-world scenario, a False Negative (failing to predict a customer who churns, costing $500 in lost revenue) is far more expensive than a False Positive (giving an unnecessary $10 discount to a loyal customer). By optimizing the model to minimize financial loss rather than just the error count, we can create a more profitable and strategically valuable tool.

## ✅ Conclusion

This project successfully developed a machine learning model capable of predicting customer transactions from a highly imbalanced and anonymized dataset. The final LightGBM model, optimized through hyperparameter tuning and threshold adjustment, provides a balanced approach to identifying potential transactions. The final leaderboard score of 0.765 ROC-AUC, and the analysis of its drop from the validation score, powerfully demonstrates the most critical takeaway: robust validation strategies are essential for building models that generalize effectively against real-world data drift.




















