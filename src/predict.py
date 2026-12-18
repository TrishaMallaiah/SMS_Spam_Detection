import joblib
from src.preprocessing import clean_text

# Load the trained Naive Bayes model
model = joblib.load("models/spam_model.pkl")

def predict_message(message):

    # Clean the input message
    cleaned_message = clean_text(message)

    # Predict the message
    prediction = model.predict([cleaned_message])[0]

    if prediction == 1:
        return "SPAM"
    else:
        return "LEGITIMATE"


# Test prediction
if __name__ == "__main__":

    message = input("Enter an SMS message: ")

    result = predict_message(message)

    print("\nPrediction:", result)
