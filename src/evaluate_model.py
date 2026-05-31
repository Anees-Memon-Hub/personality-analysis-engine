import pandas as pd
import os
import sys
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# import preprocessing
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from data_preprocessing import clean_text

# ==============================
# PATHS
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "Emotion_classify_Data.csv")

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv(DATA_PATH)

df = df.rename(columns={
    "Comment": "text",
    "Emotion": "label"
})

df["text"] = df["text"].apply(clean_text)
df = df[df["text"].str.strip() != ""]

# ==============================
# SPLIT (IMPORTANT)
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# ==============================
# LOAD MODEL
# ==============================
with open(os.path.join(BASE_DIR, "models", "model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, "models", "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

with open(os.path.join(BASE_DIR, "models", "label_encoder.pkl"), "rb") as f:
    le = pickle.load(f)

# ==============================
# TRANSFORM ONLY TEST DATA
# ==============================
X_test_vec = vectorizer.transform(X_test)
y_test_enc = le.transform(y_test)

# ==============================
# PREDICT
# ==============================
y_pred = model.predict(X_test_vec)

# ==============================
# EVALUATE
# ==============================
accuracy = accuracy_score(y_test_enc, y_pred)

print("\n==============================")
print("REAL TEST ACCURACY")
print("==============================")
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:\n")
print(classification_report(y_test_enc, y_pred, target_names=le.classes_))