import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# 1. Load dataset
df = pd.read_csv("intent_dataset.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["intent"], test_size=0.25, random_state=42, stratify=df["intent"]
)

# 2. Classical Baseline 1: TF-IDF + Multinomial Naive Bayes (SIC Ch. 5 & 7)
nb_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
    ("clf", MultinomialNB())
])
nb_pipeline.fit(X_train, y_train)
nb_preds = nb_pipeline.predict(X_test)
print(f"Naive Bayes Accuracy: {accuracy_score(y_test, nb_preds):.2f}")

# 3. Classical Baseline 2: TF-IDF + Linear SVM (SIC Ch. 5)
svm_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
    ("clf", LinearSVC())
])
svm_pipeline.fit(X_train, y_train)
svm_preds = svm_pipeline.predict(X_test)
print(f"Linear SVM Accuracy: {accuracy_score(y_test, svm_preds):.2f}")
print("\nClassification Report (Linear SVM):\n", classification_report(y_test, svm_preds))

# 4. Save the best classical model
joblib.dump(svm_pipeline, "intent_model.joblib")
print("Saved trained model to intent_model.joblib")