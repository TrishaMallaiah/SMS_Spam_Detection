import joblib
import pandas as pd

from src.preprocessing import load_dataset, clean_text

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load dataset
df = load_dataset("dataset/spam.csv")

# 2. Clean messages
df["message"] = df["message"].apply(clean_text)

# 3. Prepare input and output
X = df["message"]
y = df["label"].replace({"ham": 0, "spam": 1}).astype(int)

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Additional labelled training examples

extra_messages = [
    # Spam messages (label 1)
    "Your account has been suspended. Verify your details immediately.",
    "Congratulations! You have won a free cash prize. Claim now.",
    "Your parcel is waiting. Pay a small fee to receive delivery.",
    "You have been selected for a work from home job. Apply now.",
    "Your refund is ready. Submit your bank details to receive payment.",
    "URGENT! Your bank account needs verification. Click here now.",
    "Claim your exclusive reward before the offer expires.",
    "You are eligible for a special loan. Apply immediately.",
    "Your mobile number has won a lucky draw prize.",
    "Earn money daily from home. Register today.",

    # Legitimate messages (label 0)
    "I will reach college in ten minutes.",
    "Please call me when you are free.",
    "Thank you for sharing the notes.",
    "Are we meeting at the library today?",
    "I will send you the assignment tomorrow.",
    "Please bring your notebook to class.",
    "I have reached home safely.",
    "Let me know when the meeting starts.",
    "Happy birthday! Have a wonderful day.",
    "I will call you after finishing my work."
]

extra_labels = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0
]

# Add examples only to training data
X_train = pd.concat([
    X_train,
    pd.Series([clean_text(msg) for msg in extra_messages])
], ignore_index=True)

y_train = pd.concat([
    y_train,
    pd.Series(extra_labels)
], ignore_index=True)


# 5. Create Naive Bayes pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )),
    ("classifier", MultinomialNB(alpha=0.1))
])

# 6. Train model
model.fit(X_train, y_train)

# 7. Make predictions
predictions = model.predict(X_test)

# 8. Evaluate model
print("\n--- Naive Bayes Model Evaluation ---")

print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions, zero_division=0))
print("Recall:", recall_score(y_test, predictions, zero_division=0))
print("F1 Score:", f1_score(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 9. Save model
joblib.dump(model, "models/spam_model.pkl")

print("\nNaive Bayes model saved successfully!")
