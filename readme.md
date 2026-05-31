# Emotion detection from text

## Overview

Personality Analysis Engine is a Machine Learning based web application that predicts and analyzes personality traits from textual input. The system processes user text, performs preprocessing, extracts meaningful features, and predicts personality categories using trained Machine Learning models.

The project is built using Python and Streamlit, providing an interactive and user-friendly interface for personality prediction.

---

# Features

* Text preprocessing and cleaning
* Personality prediction from text input
* Machine Learning based classification
* Interactive Streamlit web interface
* Trained model loading and prediction system
* Organized project structure
* Easy to run and deploy

---

# Technologies Used

## Programming Language

* Python

## Libraries and Frameworks

* pandas
* numpy
* scikit-learn
* streamlit
* pickle
* re

---

# Project Structure

```bash
personality-analysis-engine/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── dataset.csv
│
├── models/
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   └── predict.py
│
├── requirements.txt
├── readme.md
└── .gitignore
```

---

# How the Project Works

## Step 1: User Input

The user enters text into the Streamlit web application.

## Step 2: Text Preprocessing

The input text is cleaned using preprocessing techniques such as:

* Lowercasing
* Removing special characters
* Removing unnecessary spaces
* Cleaning unwanted symbols

## Step 3: Feature Extraction

The cleaned text is converted into numerical vectors using:

* TF-IDF Vectorization

## Step 4: Prediction

The trained Machine Learning model predicts the personality category based on the processed text.

---

# Machine Learning Model

The project uses:

* Logistic Regression

The model is trained on labeled textual personality data and evaluated using standard classification metrics.

---

# Model Evaluation

The performance of the model is measured using:

* Accuracy
* Precision
* Recall
* F1-Score
* Classification Report

---

# Installation Guide

## Step 1: Clone or Download the Project

Download the project folder and extract it.

---

## Step 2: Create Virtual Environment

```bash
python -m venv venv
```

---

## Step 3: Activate Virtual Environment

### Windows

```bash
venv\Scripts\activate
```

---

## Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Project

## Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

After running the command, Streamlit will provide a local URL in the terminal. Open it in your browser to use the application.

---

# Important Files

## streamlit_app.py

Responsible for:

* Creating the web interface
* Taking user input
* Displaying prediction results

---

## data_preprocessing.py

Responsible for:

* Cleaning text data
* Preprocessing functions

### Main Function

```python
clean_text(text)
```

---

## train_model.py

Responsible for:

* Loading dataset
* Training the model
* Evaluating performance
* Saving trained models

---

## predict.py

Responsible for:

* Loading saved models
* Predicting personality from user input

---

# Saved Model Files

The trained models are stored inside:

```bash
models/
```

Example:

```bash
models/model.pkl
models/vectorizer.pkl
```

---

# Example Workflow

```text
User Input
   ↓
Text Cleaning
   ↓
TF-IDF Vectorization
   ↓
Machine Learning Model
   ↓
Predicted Personality
```

---

# Advantages of the Project

* Beginner friendly
* Interactive UI using Streamlit
* Fast predictions
* Easy to extend with advanced ML models
* Simple and organized structure

---

# Future Improvements

Possible future enhancements include:

* Deep Learning integration
* Better UI design
* Multiple personality trait prediction
* Real-time text analysis
* Cloud deployment
* API integration

---

# Requirements

Example `requirements.txt`

```txt
pandas
numpy
scikit-learn
streamlit
```

---

# Conclusion

This project demonstrates how Machine Learning and Natural Language Processing can be used to analyze personality traits from text input. It provides a complete pipeline from preprocessing to prediction and serves as a strong foundation for advanced NLP applications.

---


