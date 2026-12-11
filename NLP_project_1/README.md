# NLP Project 1 - Sentiment Analysis (Arabic + English)

Sentiment analysis for Arabic and English reviews, plus automatic language detection.

## What it does

Given a piece of text, `main.py` detects its language and predicts whether the sentiment is positive or negative.

```
$ python main.py --text "الفيلم ده جميل جدًا"
Text: الفيلم ده جميل جدًا
Language: ar
Sentiment: positive
```

## Structure

| Path | Description |
| --- | --- |
| `training_arabic.ipynb` | Trains the Arabic sentiment model |
| `training_english.ipynb` | Trains the English sentiment model |
| `language_detector.ipynb` | Rule-based language detection |
| `main.py` | Runs the full pipeline on a given text |
| `Arabic_model_weights.pkl` | Saved Arabic vectorizer + classifier |
| `English_model_weights.pkl` | Saved English vectorizer + classifier |

## Datasets

Not included in the repository. Place them in a `data/` folder:

- `data/Arabic Data set_Final_Data.csv`
- `data/MovieReviewTrainingDatabase.csv`

## Setup

```
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Results

| Model | Data | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| Arabic sentiment | 38,121 reviews | 87.8% | 87.0% |
| English sentiment | 25,000 reviews | 89.2% | 89.2% |
| Language detection | 2,000 samples | 96.2% ar / 100% en | - |

## Method

- Arabic: diacritics removal, letter normalization, punctuation and digit removal, stop-word list (negation words kept), ISRI stemming.
- English: lowercasing, punctuation removal, stop-word removal (negation words kept), WordNet lemmatization.
- Both: TF-IDF (unigrams + bigrams, 50k features) + Logistic Regression.