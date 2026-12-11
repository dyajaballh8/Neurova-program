import re
import pickle
import argparse

import nltk
from nltk.corpus import stopwords
from nltk.stem import ISRIStemmer, WordNetLemmatizer

AR_STOP = set(stopwords.words("arabic")) - {"لا", "لم", "لن", "ليس", "غير"}
EN_STOP = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
AR_STEMMER = ISRIStemmer()
EN_LEMMA = WordNetLemmatizer()


def clean_ar(text):
    text = str(text)
    text = re.sub(r"[ًٌٍَُِّْ]", "", text)
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه")):
        text = text.replace(a, b)
    text = re.sub(r"[^ا-ي\s]", " ", text)
    tokens = [t for t in text.split() if t not in AR_STOP]
    return " ".join(AR_STEMMER.stem(t) for t in tokens)


def clean_en(text):
    text = str(text).lower()
    text = text.replace("'", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in EN_STOP]
    return " ".join(EN_LEMMA.lemmatize(t) for t in tokens)


def detect_lang(text):
    text = str(text)
    ar = sum(1 for ch in text if 0x0600 <= ord(ch) <= 0x06FF)
    en = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    if ar == 0 and en == 0:
        return "unknown"
    return "ar" if ar >= en else "en"


MODELS = {}


def analyze(text):
    lang = detect_lang(text)
    if lang == "unknown":
        return {"language": "unknown", "sentiment": None}
    if lang not in MODELS:
        name = "Arabic" if lang == "ar" else "English"
        with open(name + "_model_weights.pkl", "rb") as f:
            MODELS[lang] = pickle.load(f)
    bundle = MODELS[lang]
    clean = clean_ar if lang == "ar" else clean_en
    x = bundle["vectorizer"].transform([clean(text)])
    label = bundle["classifier"].predict(x)[0]
    if isinstance(label, str):
        sentiment = label.lower()
    else:
        sentiment = "positive" if label == 1 else "negative"
    return {"language": lang, "sentiment": sentiment}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    result = analyze(args.text)
    print("Text:", args.text)
    print("Language:", result["language"])
    print("Sentiment:", result["sentiment"])