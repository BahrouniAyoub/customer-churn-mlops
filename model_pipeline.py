from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import joblib

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def prepare_data(date_filename):
    df = pd.read_csv(date_filename)

    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    columns_to_drop = ["Surname", "Geography"]

    df = df.drop(columns_to_drop, axis=1)
    x = df.drop(["Exited"], axis=1)
    y = df["Exited"]
    x.drop(
        columns=[
            "RowNumber",
            "CustomerId",
        ],
        inplace=True,
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )

    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train, n_estimators=100):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=1,
    )

    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    y_pred = model.predict(x_test)
    accuracy = (y_pred == y_test).mean()

    print("Accuracy score:" + str(accuracy * 100))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    matrix = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:\n", matrix)

    return accuracy


def save_model(model, filename):
    joblib.dump(model, filename)

    print("Model saved successfully!")


def load_model(filename):
    model = joblib.load(filename)
    print("Model loaded successfully!")

    return model


def log_experiment(model, x_test, y_test):
    """Track model parameters, metrics, and artifact in MLflow."""

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Customer_Churn_Prediction")

    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    with mlflow.start_run():
        # Log model hyperparameters
        mlflow.log_params(model.get_params())

        # Log evaluation metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Save trained model to MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    print("Experiment successfully logged to MLflow!")
