import joblib
import pandas as pd

def predict_sample(sample_dict):
    model = joblib.load("models/model.pkl")
    preprocessor = joblib.load("models/preprocessor.pkl")

    df = pd.DataFrame([sample_dict])

    X = preprocessor.transform(df)

    return model.predict(X)[0]
