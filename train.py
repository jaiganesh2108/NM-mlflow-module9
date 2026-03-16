import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("3churnPrediction")

telcom = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset Loaded Successfully")
print(telcom.head())    

# Replace blank spaces with NaN
telcom['TotalCharges'] = telcom['TotalCharges'].replace(" ", np.nan)

# Remove rows with missing values
telcom = telcom[telcom['TotalCharges'].notnull()]

# Reset index
telcom = telcom.reset_index(drop=True)

# Convert to float
telcom['TotalCharges'] = telcom['TotalCharges'].astype(float)


# Replace "No internet service" with "No"
replace_cols = [
    'OnlineSecurity',
    'OnlineBackup',
    'DeviceProtection',
    'TechSupport',
    'StreamingTV',
    'StreamingMovies'
]

for col in replace_cols:
    telcom[col] = telcom[col].replace({'No internet service': 'No'})


# Convert SeniorCitizen to Yes/No
telcom["SeniorCitizen"] = telcom["SeniorCitizen"].replace({1: "Yes", 0: "No"})


# ==============================
# Tenure Group Feature
# ==============================

def tenure_lab(row):

    if row["tenure"] <= 12:
        return "Tenure_0-12"

    elif row["tenure"] <= 24:
        return "Tenure_12-24"

    elif row["tenure"] <= 48:
        return "Tenure_24-48"

    elif row["tenure"] <= 60:
        return "Tenure_48-60"

    else:
        return "Tenure_gt_60"


telcom['tenure_group'] = telcom.apply(tenure_lab, axis=1)


# ==============================
# Train Test Split
# ==============================

id_col = ['customerID']
target_col = ['Churn']

train, test = train_test_split(
    telcom,
    test_size=0.25,
    random_state=111
)

cols = [c for c in telcom.columns if c not in id_col + target_col]

train_X = train[cols]
train_Y = train[target_col]

test_X = test[cols]
test_Y = test[target_col]


# ==============================
# Encode Categorical Variables
# ==============================

train_X = pd.get_dummies(train_X, drop_first=True)
test_X = pd.get_dummies(test_X, drop_first=True)

train_X, test_X = train_X.align(test_X, join='left', axis=1, fill_value=0)


# ==============================
# Convert Target Column
# ==============================

target_map = {'Yes': 1, 'No': 0}

train_Y = train_Y.replace(target_map)
test_Y = test_Y.replace(target_map)

train_Y = train_Y.values.ravel()
test_Y = test_Y.values.ravel()


# ==============================
# Model Evaluation Function
# ==============================

def telecom_churn_prediction(model, train_x, test_x, train_y, test_y):

    model.fit(train_x, train_y)

    predictions = model.predict(test_x)

    probabilities = model.predict_proba(test_x)

    accuracy = accuracy_score(test_y, predictions)

    roc_auc = roc_auc_score(test_y, probabilities[:, 1])

    f1 = f1_score(test_y, predictions)

    print("Accuracy:", accuracy)
    print("ROC AUC:", roc_auc)
    print("F1 Score:", f1)

    return accuracy, roc_auc, f1


# ==============================
# Train Model with MLflow
# ==============================

with mlflow.start_run(run_name="KNN_Model"):

    knn = KNeighborsClassifier(
        n_neighbors=5,
        leaf_size=30
    )

    accuracy, roc_auc, f1 = telecom_churn_prediction(
        knn,
        train_X,
        test_X,
        train_Y,
        test_Y
    )

    # Log Parameters
    mlflow.log_param("n_neighbors", 5)
    mlflow.log_param("leaf_size", 30)

    # Log Metrics
    mlflow.log_metric("Accuracy", accuracy)
    mlflow.log_metric("ROC_AUC", roc_auc)
    mlflow.log_metric("F1_score", f1)

    # Log Model
    mlflow.sklearn.log_model(
        knn,
        "knn_churn_model"
    )

    print("Model logged successfully to MLflow!")


print("Training Complete")