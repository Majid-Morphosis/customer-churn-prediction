import joblib
from sklearn.ensemble import RandomForestClassifier

def train_model(X_train, y_train, preprocessor):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    joblib.dump(model, "models/model.pkl")
    joblib.dump(preprocessor, "models/preprocessor.pkl")

    return model
