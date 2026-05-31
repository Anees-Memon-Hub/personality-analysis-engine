import re
# ==============================
# TEXT CLEANING FUNCTION
# ==============================
def clean_text(text):
    """
    Cleans input text for NLP model.
    This must match preprocessing used during training.
    """
    # Ensure text is string
    if not isinstance(text, str):
        text = str(text)

    # Lowercase
    text = text.lower()

    # Remove non-alphabet characters (punctuation, numbers, etc.)
    text = re.sub(r'[^a-z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ==============================
# OPTIONAL: BULK CLEANING
# ==============================
def clean_text_series(series):
    """
    Apply clean_text to a pandas Series
    """
    return series.apply(clean_text)