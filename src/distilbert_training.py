import pandas as pd
import re
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset

# ---------------- LOAD DATA ---------------- #
df = pd.read_csv("data/raw/mbti_1.csv")

# ---------------- CLEAN TEXT ---------------- #
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)

    # remove MBTI labels (IMPORTANT)
    text = re.sub(
        r"\b(intj|intp|entj|entp|infj|infp|enfj|enfp|istj|isfj|estj|esfj|istp|isfp|estp|esfp)\b",
        "",
        text
    )

    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["posts"] = df["posts"].apply(clean_text)

# ---------------- ENCODE LABELS ---------------- #
le = LabelEncoder()
df["label"] = le.fit_transform(df["type"])

# ---------------- SPLIT ---------------- #
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["posts"],
    df["label"],
    test_size=0.1,
    stratify=df["label"],
    random_state=42
)

# ---------------- TOKENIZER ---------------- #
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

train_dataset = Dataset.from_dict({
    "text": list(train_texts),
    "label": list(train_labels)
})

val_dataset = Dataset.from_dict({
    "text": list(val_texts),
    "label": list(val_labels)
})

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# ---------------- MODEL ---------------- #
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=16
)

# ---------------- METRICS ---------------- #
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=1)
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc}

# ---------------- TRAINING SETTINGS ---------------- #
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=1,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=10
)

# ---------------- TRAINER ---------------- #
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# ---------------- TRAIN ---------------- #
trainer.train()

# ---------------- EVALUATE ---------------- #
results = trainer.evaluate()
print("\n🔥 Final Evaluation:", results)

# ---------------- SAVE MODEL ---------------- #
model.save_pretrained("models/distilbert_model")
tokenizer.save_pretrained("models/distilbert_model")

print("\n✅ DistilBERT trained and saved!")