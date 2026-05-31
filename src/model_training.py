import pandas as pd
import os
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# import your preprocessing
from data_preprocessing import clean_text


# ==============================
# 1. LOAD DATA
# ==============================
df = pd.read_csv("data/raw/Emotion_classify_Data.csv")

print("Columns:", df.columns)


# ==============================
# 2. FIX COLUMN NAMES
# ==============================
if "Comment" in df.columns and "Emotion" in df.columns:
    df = df.rename(columns={"Comment": "text", "Emotion": "label"})
else:
    raise ValueError("Dataset must contain 'Comment' and 'Emotion' columns")


# ==============================
# 3. CLEAN TEXT
# ==============================
df["text"] = df["text"].apply(clean_text)


# ==============================
# 4. REMOVE EMPTY ROWS
# ==============================
df = df[df["text"].str.strip() != ""]


# ==============================
# 5. ENCODE LABELS
# ==============================
le = LabelEncoder()
df["label"] = le.fit_transform(df["label"])

print("\nClasses:", list(le.classes_))


# ==============================
# 6. TRAIN-TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


# ==============================
# 7. TF-IDF VECTORIZATION
# ==============================
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)


# ==============================
# 8. MODEL TRAINING
# ==============================
model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)


# ==============================
# 9. PREDICTIONS
# ==============================
y_pred = model.predict(X_test)


# ==============================
# 10. EVALUATION
# ==============================
accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL RESULTS")
print("==============================")
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=le.classes_))


# ==============================
# 11. SAVE MODELS
# ==============================
os.makedirs("models", exist_ok=True)

with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("\n✅ Models saved successfully!")