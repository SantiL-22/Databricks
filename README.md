# Diabetes Prediction with PySpark & Databricks

This repository contains a hands-on project utilizing **PySpark** on **Databricks** to predict the onset of diabetes based on diagnostic measures. The project implements a complete Machine Learning pipeline, from data ingestion and cleaning to feature engineering, model training, and experiment tracking using **MLflow**.

## 🛠️ Tech Stack & Tools

- **Apache Spark / PySpark**: For distributed data processing and machine learning (`pyspark.sql`, `pyspark.ml`).
- **Databricks**: As the unified analytics platform for running the Spark cluster and notebooks.
- **MLflow**: For tracking machine learning experiments, logging parameters, and saving models.
- **Python Libraries**: `pandas`, `matplotlib`, `seaborn` for data manipulation, conversion, and visualization.

## 📊 Dataset

The project uses a Diabetes dataset containing several medical predictor variables and a target variable (`Outcome`/`label`):
- **Pregnancies**: Number of times pregnant
- **Glucose**: Plasma glucose concentration
- **BloodPressure**: Diastolic blood pressure (mm Hg)
- **SkinThickness**: Triceps skin fold thickness (mm)
- **Insulin**: 2-Hour serum insulin (mu U/ml)
- **BMI**: Body mass index (weight in kg/(height in m)^2)
- **DiabetesPedigreeFunction**: Diabetes pedigree function
- **Age**: Age (years)
- **Target**: `label` (1 = Diabetes, 0 = No Diabetes)

## 🚀 Project Workflow

### 1. Data Cleaning & Preprocessing
- Renamed the target attribute to standard `label`.
- Identified and analyzed anomalous `0` values in continuous columns (Glucose, BloodPressure, SkinThickness, Insulin, BMI) treating them as missing values.
- Implemented imputation strategies (median imputation) within the Spark ML Pipeline.

### 2. Exploratory Data Analysis (EDA)
- **Target Distribution**: Visualized the balance/imbalance of the target variable.
- **Feature Distribution**: Grouped histograms to observe variable behavior against the target.
- **Correlation Matrix**: Analyzed relationships among numeric variables to identify multicollinearity and predictive power.

### 3. Feature Engineering
Created new categorical and interaction features to boost model performance:
- **Binning / Bucketing**: 
  - `BMI_bucket`: Grouped BMI into distinct weight categories (using `Bucketizer`).
  - `Age_bucket`: Categorized ages into different groups (using `when` statements).
- **Interactions**:
  - `Glucose_BMI_interaction` (`Glucose` * `BMI`)
  - `Age_Pedigree_interaction` (`Age` * `DiabetesPedigreeFunction`)

### 4. Machine Learning Pipeline & MLflow Tracking
- Split the data into Train (70%), Validation (15%), and Test (15%) sets.
- Built a robust `Pipeline` with PySpark ML encompassing all preprocessing, feature assembly (`VectorAssembler`), scaling, and modeling.
- Trained multiple predictive models:
  - **Logistic Regression (Tuned)**
  - **Random Forest Classifier (Tuned)**
- Integrated **MLflow** (`mlflow.start_run()`) to systematically log:
  - Hyperparameters and processing strategies.
  - Evaluation metrics (Area Under ROC, Accuracy, Precision, Recall, F1-Score).
  - Databricks Unity Catalog / DBFS paths mapping.

## ⚙️ How to Run

1. **Environment Setup**: Ensure you have access to a Databricks workspace.
2. **Import Notebook**: Import the `Databricks-HandsOnProject.ipynb` file into your Databricks environment.
3. **Load Data**: Ensure the `diabetes.csv` is uploaded to your Databricks File System (DBFS) or registered as a table in the Spark catalog (`workspace.default.diabetes` as per the notebook).
4. **Cluster Execution**: Attach the notebook to an active Spark cluster and select "Run All".
5. **Review MLflow**: Open the "Experiments" tab in Databricks to view the logged models and compare their performance.

---
*Created as part of a Cloud Computing & Big Data analytics practical exercise.*
