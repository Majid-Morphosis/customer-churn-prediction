from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pandas as pd

def preprocess(df):

    y = df["churn"]
    X = df.drop(["churn", "customer_id"], axis=1)

    categorical_features = ["country", "gender"]
    numerical_features = [
        "credit_score", "age", "tenure", "balance",
        "products_number", "credit_card",
        "active_member", "estimated_salary"
    ]


    numeric_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        drop="first", handle_unknown="ignore"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    return X_train, X_test, y_train, y_test, preprocessor
