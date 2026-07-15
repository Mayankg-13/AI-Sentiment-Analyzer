import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

print("Loading dataset...")

# Load dataset
df = pd.read_csv("data.csv")

# Keep only required columns
df = df[['review', 'sentiment']]

# Convert labels to numbers
df['sentiment'] = df['sentiment'].map({
    'positive': 1,
    'negative': 0
})

X = df['review']
y = df['sentiment']

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Creating TF-IDF vectorizer...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english'
)

X_train_vec = vectorizer.fit_transform(X_train)

print("Training Logistic Regression model...")

model = LogisticRegression(max_iter=1000)

model.fit(X_train_vec, y_train)

accuracy = model.score(
    vectorizer.transform(X_test),
    y_test
)

print(f"\nModel Accuracy: {accuracy*100:.2f}%")

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel saved successfully!")