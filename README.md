# Telco Customer Churn Prediction

## Project Overview

This project focuses on predicting customer churn for a telecom company using machine learning techniques. Customer churn is a critical problem for businesses, and accurately predicting which customers are likely to churn can help companies take proactive measures to retain them. The dataset used for this project contains various customer attributes and service usage details.

## Table of Contents

- [Project Overview](#project-overview)
- [Data Source](#data-source)
- [Technologies Used](#technologies-used)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Data Preprocessing](#data-preprocessing)
- [Model Training](#model-training)
- [Model Evaluation](#model-evaluation)
- [Predictive System](#predictive-system)
- [Future Enhancements](#future-enhancements)

## Data Source

The dataset `WA_Fn-UseC_-Telco-Customer-Churn.csv` contains information about a fictional telecom company's customers, including services signed up for, contract terms, gender, age group, partners, dependents, and churn status.

## Technologies Used

- Python
- Pandas (for data manipulation)
- NumPy (for numerical operations)
- Matplotlib (for data visualization)
- Seaborn (for data visualization)
- Scikit-learn (for machine learning models and preprocessing)
- Imblearn (for handling imbalanced datasets)
- XGBoost (for gradient boosting model)

## Exploratory Data Analysis (EDA)

During the EDA phase, the following insights were gathered:

- **Data Dimensions:** The dataset contains 7043 rows and 21 columns initially.
- **Missing Values:** No explicit missing values were found, but a column `TotalCharges` contained empty strings which were treated as missing and replaced with `0.0`.
- **Data Types:** `customerID` was an object and was dropped. `TotalCharges` was initially an object but converted to float after handling empty strings. Other columns were a mix of numerical (int64, float64) and categorical (object) types.
- **Target Variable Distribution:** The `Churn` column showed class imbalance, with 'No' (non-churn) customers significantly outnumbering 'Yes' (churn) customers.
- **Numerical Feature Analysis:** Histograms and box plots were used to visualize the distributions of `tenure`, `MonthlyCharges`, and `TotalCharges`. Correlation heatmap showed a strong positive correlation between `tenure` and `TotalCharges`.
- **Categorical Feature Analysis:** Count plots were generated for all categorical features to understand their distributions.

## Data Preprocessing

1.  **Customer ID Removal:** The `customerID` column was dropped as it is not relevant for model training.
2.  **Handling Empty Strings:** Empty strings in the `TotalCharges` column were replaced with `0.0` and the column was converted to a float data type.
3.  **Target Encoding:** The `Churn` target variable was label encoded (`Yes` -> 1, `No` -> 0).
4.  **Categorical Feature Encoding:** All other categorical features (object data type) were label encoded using `sklearn.preprocessing.LabelEncoder`. The encoders were saved using `pickle` for future use in the predictive system.
5.  **Data Splitting:** The data was split into training (80%) and testing (20%) sets using `train_test_split`.
6.  **Handling Class Imbalance:** The training data's class imbalance in the `Churn` target variable was addressed using `SMOTE` (Synthetic Minority Oversampling Technique) to create a balanced dataset for training.

## Model Training

Three classification models were trained and evaluated using 5-fold cross-validation on the SMOTE-resampled training data:

-   **Decision Tree Classifier**
-   **Random Forest Classifier**
-   **XGBoost Classifier**

Cross-validation accuracies (default parameters):

-   Decision Tree: 0.78
-   Random Forest: 0.84
-   XGBoost: 0.83

Random Forest Classifier showed the highest accuracy among the default models, so it was chosen for further evaluation.

## Model Evaluation

The chosen Random Forest Classifier was evaluated on the unseen test dataset. The evaluation metrics were:

-   **Accuracy Score:** 0.778
-   **Confusion Matrix:**
    ```
    [[878 158]
     [154 219]]
    ```
-   **Classification Report:**
    ```
                  precision    recall  f1-score   support

               0       0.85      0.85      0.85      1036
               1       0.58      0.59      0.58       373

        accuracy                           0.78      1409
       macro avg       0.72      0.72      0.72      1409
    weighted avg       0.78      0.78      0.78      1409
    ```

The model was saved as `customer_churn_model.pkl` along with the feature names.

## Predictive System

A predictive system was built to demonstrate how to use the trained model. It takes new customer input, preprocesses it using the saved label encoders, and then predicts whether the customer will churn, along with the probability of churn.

**Example Prediction:**

For a sample input customer, the model predicted `Not Churn` with a probability of `[[0.78 0.22]]` (0.78 for 'No Churn', 0.22 for 'Churn').

## Future Enhancements

1.  **Hyperparameter Tuning:** Implement hyperparameter optimization techniques (e.g., GridSearchCV, RandomizedSearchCV) for the selected models to further improve performance.
2.  **Model Selection:** Explore a wider range of machine learning models (e.g., Logistic Regression, SVM, Gradient Boosting variants).
3.  **Downsampling:** Investigate the effects of downsampling techniques in addition to or instead of oversampling (SMOTE) to handle class imbalance.
4.  **Addressing Overfitting:** Implement strategies to combat potential overfitting, such as regularisation, feature selection, or ensemble methods with diverse base learners.
5.  **Stratified K-Fold Cross-Validation:** Utilize stratified k-fold cross-validation for more robust evaluation, especially with imbalanced datasets.
6.  **Feature Engineering:** Create new features from existing ones to potentially capture more predictive information.
7.  **Deep Learning Models:** Explore neural network architectures for churn prediction.
