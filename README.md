# Telco Customer Churn Prediction with MLflow

This project builds a **Customer Churn Prediction model** using the Telco Customer dataset and tracks experiments using **MLflow**.

The model is trained using **Scikit-learn (KNN Classifier)** and all parameters, metrics, and models are logged to the MLflow tracking server.

---

# Project Overview

Customer churn prediction helps telecom companies identify customers who are likely to leave their service.

This project demonstrates:

* Data preprocessing
* Feature engineering
* Model training
* Model evaluation
* Experiment tracking using MLflow

---

# Technologies Used

* Python 3.11
* Pandas
* NumPy
* Scikit-learn
* MLflow
* Flask (dependency for MLflow)

---

# Dataset

Dataset used: **Telco Customer Churn Dataset**

File name:

WA_Fn-UseC_-Telco-Customer-Churn.csv

This dataset contains telecom customer details including:

* Customer ID
* Gender
* Tenure
* Monthly Charges
* Total Charges
* Services subscribed
* Churn status

Target variable:

Churn → Yes / No

---

# Project Folder Structure

```
churn_mlflow_project
│
├── train.py
├── README.md
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── mlruns/                # MLflow experiment artifacts
│
├── mlflow.db              # MLflow tracking database
│
└── requirements.txt
```

---

# Clone the Repository

Open **Command Prompt / PowerShell** and run:

```
git clone https://github.com/your-username/churn-mlflow-project.git
```

Move into the project directory:

```
cd churn-mlflow-project
```

---

# Install Dependencies

Install required Python packages:

```
pip install -r requirements.txt
```

Or install manually:

```
pip install flask==2.1.0
pip install werkzeug==2.1.2
pip install mlflow
pip install pandas
pip install numpy
pip install scikit-learn
pip install statsmodels
```

---

# Start MLflow Tracking Server

Open **Command Prompt / PowerShell** inside the project folder and run:

```
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

If MLflow command is not recognized:

```
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

The MLflow UI will start at:

```
http://127.0.0.1:5000
```

---

# Train the Model

Open **another terminal** in the same project folder and run:

```
python train.py
```

This script will:

1. Load the dataset
2. Clean and preprocess data
3. Encode categorical variables
4. Train a KNN model
5. Evaluate the model
6. Log experiment results to MLflow
7. Save the trained model

---

# View Experiments in MLflow

After training, open your browser and go to:

```
http://127.0.0.1:5000
```

You will see:

* Experiment: `3churnPrediction`
* Run details
* Model parameters
* Accuracy, ROC-AUC, and F1 Score
* Logged model artifacts

---

# Model Metrics Logged

The following metrics are tracked in MLflow:

* Accuracy
* ROC-AUC Score
* F1 Score

---

# Example Output

```
Accuracy: 0.75
ROC AUC: 0.73
F1 Score: 0.48
Model logged successfully to MLflow!
```

---

# Future Improvements

* Add Logistic Regression model
* Add Random Forest classifier
* Hyperparameter tuning
* Deploy model using FastAPI
* Build dashboard for predictions

---

# Author

JG
Computer Science Engineer
Machine Learning & Backend Development
