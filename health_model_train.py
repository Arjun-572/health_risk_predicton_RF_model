import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import pickle
import mlflow
import mlflow.sklearn

# Set experiment name (creates one if not existing)
mlflow.set_experiment("Health_Risk_Prediction")

# Load dataset
data = pd.read_csv("health_data.csv")

# Encode yes/no columns to 1/0
le = LabelEncoder()
for col in ['sleep', 'smoking', 'alcohol', 'bad_habits', 'exercise']:
    data[col] = le.fit_transform(data[col])

# Encode risk: low=0, high=1
data['risk'] = data['risk'].map({'low': 0, 'high': 1})

# Split data
X = data[['sleep', 'smoking', 'alcohol', 'bad_habits', 'exercise']]
y = data['risk']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Start MLflow run
with mlflow.start_run():
    # Model training
    n_estimators = 100
    random_state = 42
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Log parameters and metrics
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("random_state", random_state)
    mlflow.log_metric("accuracy", acc)

    # Log model
    mlflow.sklearn.log_model(model, "health_risk_model")

    # Optionally, save locally too
    pickle.dump(model, open("health_risk_model.pkl", "wb"))
    print(f"✅ Model trained with accuracy: {acc:.2f}")
    print("✅ Model saved as health_risk_model.pkl and logged to MLflow")
