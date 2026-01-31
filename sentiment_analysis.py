# ================================
# Sentiment Analysis using Naive Bayes
# Single Complete Code (Viva Friendly)
# ================================

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download stopwords (run once)
nltk.download('stopwords')

# Sample dataset
data = {
    "text": [
        "I love this movie",
        "This product is amazing",
        "I am very happy with the service",
        "This is the worst experience",
        "I hate this item",
        "Very bad quality",
        "Excellent performance",
        "Not good at all",
        "I am disappointed",
        "Absolutely fantastic"
    ],
    "label": [
        "positive", "positive", "positive",
        "negative", "negative", "negative",
        "positive", "negative", "negative", "positive"
    ]
}

df = pd.DataFrame(data)

# Text preprocessing
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(preprocess)

# Feature extraction using TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Test with new sentences
def predict_sentiment(sentence):
    sentence = preprocess(sentence)
    vector = vectorizer.transform([sentence])
    return model.predict(vector)[0]

print("\nTest Results:")
print("Sentence: I really like this product →", predict_sentiment("I really like this product"))
print("Sentence: This is very bad and disappointing →", predict_sentiment("This is very bad and disappointing"))
