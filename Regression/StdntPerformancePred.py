import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_URL = "https://raw.githubusercontent.com/GreatTitanDev/Student_performence_prediction/8038560c86a71207bae7018ea19f47f82e7c9085/student-mat.csv"
DATA_FILE = Path(__file__).with_name("student-mat.csv")


def download_data() -> None:
    """Download the student dataset if it is not saved locally."""
    if DATA_FILE.exists():
        return

    print("Downloading student-mat.csv...")
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)


def main() -> None:
    download_data()
    data = pd.read_csv(DATA_FILE)

    # G3 is the final grade; the other columns are used to predict it.
    X = data.drop(columns=["G3"])
    y = data["G3"]

    # Convert text columns to numbers and leave numeric columns as they are.
    categorical_columns = X.select_dtypes(include=["object", "string"]).columns
    numerical_columns = X.select_dtypes(include=["number"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("category", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
            ("number", "passthrough", numerical_columns),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regression", LinearRegression()),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Student Performance Regression")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows:  {len(X_test)}")
    print(f"MAE:  {mean_absolute_error(y_test, predictions):.2f}")
    print(f"RMSE: {mean_squared_error(y_test, predictions) ** 0.5:.2f}")
    print(f"R2:   {r2_score(y_test, predictions):.2f}")


if __name__ == "__main__":
    main()
