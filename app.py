
import os
import warnings
import sys
import logging
import dagshub

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from urllib.parse import urlparse
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from mlflow.models import infer_signature

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)

    return rmse, mae, r2


if __name__ == "__main__":

    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Load dataset
    csv_url = (
        "https://raw.githubusercontent.com/mlflow/mlflow/"
        "master/tests/datasets/winequality-red.csv"
    )

    try:
        data = pd.read_csv(csv_url, sep=";")
    except Exception as e:
        logger.exception("Unable to download dataset")
        raise e

    # Train-test split
    train, test = train_test_split(data, random_state=40)

    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)

    train_y = train["quality"]
    test_y = test["quality"]

    # Hyperparameters
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    # DagsHub remote tracking
    # remote_server_uri = (
    #     "https://dagshub.com/HarshSharma17/Mlflow_project.mlflow"
    # )

    # mlflow.set_tracking_uri(remote_server_uri)

    dagshub.init(
    repo_owner="HarshSharma17",
    repo_name="Mlflow_project",
    mlflow=True)

    # Experiment name
    mlflow.set_experiment("Wine_Quality_ElasticNet")

    with mlflow.start_run():

        # Model training
        lr = ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            random_state=42
        )

        lr.fit(train_x, train_y)

        # Predictions
        predictions = lr.predict(test_x)

        # Evaluation
        rmse, mae, r2 = eval_metrics(test_y, predictions)

        print(f"ElasticNet (alpha={alpha}, l1_ratio={l1_ratio})")
        print(f"RMSE: {rmse}")
        print(f"MAE: {mae}")
        print(f"R2: {r2}")

        # Log parameters
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_param("random_state", 42)

        # Log metrics
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        # Model signature
        signature = infer_signature(train_x, predictions)

        # Log model
        mlflow.sklearn.log_model(
            lr,
            artifact_path="model",
            signature=signature,
            input_example=train_x.head(5)
        )

        print("Experiment tracking URI:", mlflow.get_tracking_uri())
        print("Run ID:", mlflow.active_run().info.run_id)
        print("Experiment tracking completed!")