import joblib
from src.preprocessing import clean_text

# Load the trained model
model = joblib.load("models/spam_model.pkl")

print("Naive Bayes model loaded successfully!")
test_messages = [
    # Spam messages
    "Congratulations! You won 50000 rupees. Claim your prize now.",
    "Your bank account is blocked. Click this link to verify.",
    "Urgent! Your KYC has expired. Update details immediately.",
    "You have been selected for a work from home job. Earn 5000 daily.",
    "Your parcel is held. Pay delivery charges to release it.",
    "Claim your cashback reward before it expires.",
    "Your refund is approved. Submit your bank details to receive money.",
    "You won a free smartphone in our lucky draw.",
    "Your account will be suspended. Verify your password now.",
    "Congratulations! You are eligible for a special loan. Apply today.",

    # Legitimate messages
    "Hey, are you coming to college tomorrow?",
    "Please send me the notes after class.",
    "I will call you when I reach home.",
    "Your appointment is confirmed for tomorrow.",
    "Your order has been shipped and will arrive soon.",
    "Thank you for your payment. Your receipt is attached.",
    "Please attend the meeting at 3 PM.",
    "Mom asked me to buy vegetables on my way home.",
    "Your OTP for login is 458921. Do not share it.",
    "Happy birthday! Wishing you a wonderful year ahead."
]

print("\nTesting 20 unseen messages:\n")

for message in test_messages:
    cleaned_message = clean_text(message)
    prediction = model.predict([cleaned_message])[0]

    result = "SPAM" if prediction == 1 else "LEGITIMATE"

    print("Message:", message)
    print("Prediction:", result)
    print("-" * 60)
    actual_labels = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0
]
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

predictions = model.predict([clean_text(msg) for msg in test_messages])

print("\n--- Unseen Test Results ---")
print("Accuracy:", accuracy_score(actual_labels, predictions))
print("Precision:", precision_score(actual_labels, predictions))
print("Recall:", recall_score(actual_labels, predictions))
print("F1 Score:", f1_score(actual_labels, predictions))
print("Confusion Matrix:\n", confusion_matrix(actual_labels, predictions))