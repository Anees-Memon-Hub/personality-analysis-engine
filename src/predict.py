import pickle
import os
from data_preprocessing import clean_text

# Ensure correct path
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# Load model
with open(os.path.join(BASE_DIR, "models", "model.pkl"), "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open(os.path.join(BASE_DIR, "models", "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

# Load label encoder
with open(os.path.join(BASE_DIR, "models", "label_encoder.pkl"), "rb") as f:
    le = pickle.load(f)


def predict_personality(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)
    return le.inverse_transform(prediction)[0]


# CLI test
if __name__ == "__main__":
    user_input = input("Enter text: ")
    result = predict_personality(user_input)
    print("Predicted Personality:", result)