# Fake News Detection

Classifies news article text as **fake** or **not fake** using TF-IDF features and four scikit-learn models.

See [Use_Case_Document.pdf](Use_Case_Document.pdf) for actors, use cases and requirements.

## Workflow

1. Load `Fake.csv` (23,481 rows) and `True.csv` (21,417 rows).
2. Label them: `0` = fake, `1` = true.
3. Hold out the last 10 rows of each for manual testing (saved to `manual_testing.csv`).
4. Merge, drop `title`, `subject` and `date`, and shuffle.
5. Clean the text (lowercase, remove punctuation and words containing digits).
6. Split 75/25 into training and test sets.
7. Vectorize with `TfidfVectorizer`.
8. Train and evaluate the models, then test with pasted article text.

## Results

| Model | Test accuracy |
|---|---|
| Decision Tree | 99.65% |
| Gradient Boosting | 99.60% |
| Random Forest | 99.41% |
| Logistic Regression | 98.85% |

Test set: 11,220 articles. The shuffle, split and Decision Tree are unseeded, so results vary between runs.

> **Read these scores with caution.** The sample rows of true news carry a `(Reuters)` dateline, which the cleaning step does not remove. The models may be learning the publisher or writing style rather than whether a story is true. They do not fact-check, and performance on other sources has not been measured.

## Project structure

```
.
├── fake-news-detection.ipynb
├── README.md
├── Use_Case_Document.pdf
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
jupyter notebook fake-news-detection.ipynb
```

The dataset is not included. The notebook was written for Kaggle and reads:

```
../input/fake-news-detection/Fake.csv
../input/fake-news-detection/True.csv
```

To run it locally, place the two files anywhere you like and update these paths.

## Usage

Run all cells. In the last cells, paste an article at the input prompt to see each model's prediction:

```
LR Prediction: ...
DT Prediction: ...
GBC Prediction: ...
RFC Prediction: ...
```

## Future improvements

- Remove source markers such as `(Reuters)` and re-evaluate
- Test on articles from other publishers and time periods
- Remove URLs and HTML tags before stripping punctuation (the current order leaves those patterns unmatched)
- Set random seeds and add cross-validation
- Save the vectorizer and models, and add a web app or API
