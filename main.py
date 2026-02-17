from src.data_loader import load_data
from src.preprocessing import preprocess
from src.train import train_model
from src.evaluate import evaluate
from src.predict import predict_sample

data = load_data("data/churn.csv")

X_train, X_test, y_train, y_test, preprocessor = preprocess(data)

model = train_model(X_train, y_train, preprocessor)

evaluate(model, X_test, y_test)

sample = {
    "credit_score": 600,
    "country": "France",
    "gender": "Female",
    "age": 40,
    "tenure": 3,
    "balance": 50000,
    "products_number": 2,
    "credit_card": 1,
    "active_member": 1,
    "estimated_salary": 69000
}

result = predict_sample(sample)
print("Churn Prediction:", result)
