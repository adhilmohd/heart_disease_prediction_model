
# Heart Disease Prediction Model 

An end-to-end machine learning project that predicts whether a patient has heart disease based on clinical features using the Cleveland dataset from the UCI Machine Learning Repository.

## Project Overview
This project processes clinical patient data and trains machine learning classifiers to predict heart disease presence. It demonstrates a complete production-grade data science workflow, including:
- **Data Exploration & Visualization**: Analyzing features and correlations.
- **Data Preprocessing**: Handling missing values using median imputation.
- **Train-Test Split**: Splitting the dataset (80/20) with stratification.
- **Model Comparison**: Evaluating Logistic Regression vs. Random Forest models using 5-fold cross-validation.
- **Model Export**: Serializing the best-performing model for future clinical predictions.

## Key Tools & Technologies
- **Python**: Core programming language.
- **Pandas**: Data loading, cleaning, and preprocessing.
- **Seaborn & Matplotlib**: Visualizing data relationships and correlation heatmaps.
- **Scikit-Learn**: Building preprocessing pipelines, training models, and performing cross-validation.
- **Joblib**: Saving the final trained model.

## Key Findings & Results
- **Strongest Predictors**:
  - **thal** (Thalassemia status) showed the strongest positive correlation with heart disease (~0.52).
  - **thalach** (Maximum heart rate achieved) showed the strongest negative correlation (~-0.42).
- **Model Evaluation**:
  - **Logistic Regression**: Generalized better with a cross-validation score of ~84%.
  - **Random Forest**: Achieved a cross-validation score of ~81%.
- **Simulated Prediction**: The finalized model successfully analyzed a sample test patient, predicting "No Disease" with a probability score of 21.77%.

## How to Run
1. Open the project notebook using the **Open in Colab** badge at the top of the notebook file.
2. Run all cells in sequence to execute the data loading, processing, model training, and diagnostic test.
        
