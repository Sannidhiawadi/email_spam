import pandas as pd
import joblib

df = pd.read_csv("dataset/spam.csv")
model = joblib.load("model/spam_model.pkl")

# Test actual spam emails
spam_emails = df[df["spam"] == 1]["text"].head(5)

print("\n========== SPAM EMAIL TEST ==========")

for email in spam_emails:
    prediction = model.predict([email])[0]

    print("\nEmail:", email[:200])
    print("Predicted:", "SPAM" if prediction == 1 else "NOT SPAM")

# Test actual genuine emails
ham_emails = df[df["spam"] == 0]["text"].head(5)

print("\n========== GENUINE EMAIL TEST ==========")

for email in ham_emails:
    prediction = model.predict([email])[0]

    print("\nEmail:", email[:200])
    print("Predicted:", "SPAM" if prediction == 1 else "NOT SPAM")