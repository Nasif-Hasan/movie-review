import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ─── Download NLTK data ───────────────────────────────────────────────────────
nltk.download('stopwords')

# ─── Load Dataset ─────────────────────────────────────────────────────────────
df = pd.read_csv('IMDB Dataset.csv')
print(f"Total reviews : {len(df)}")
print(df['sentiment'].value_counts())

# ─── Label Encoding ───────────────────────────────────────────────────────────
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# ─── Text Cleaning ────────────────────────────────────────────────────────────
def clean_text(text):
    text = re.sub(r'<.*?>',       '', text)   # HTML tags সরাও
    text = re.sub(r'[^a-zA-Z\s]', '', text)   # শুধু letters রাখো
    return text.lower().strip()

df['clean'] = df['review'].apply(clean_text)
print("Cleaning done!")

# ─── Train/Test Split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['clean'], df['label'], test_size=0.2, random_state=42
)

# ─── TF-IDF Vectorization ─────────────────────────────────────────────────────
stop_words = stopwords.words('english')
vectorizer = TfidfVectorizer(max_features=10000, stop_words=stop_words, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# ─── Naive Bayes Model ────────────────────────────────────────────────────────
model = MultinomialNB(alpha=0.1)
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)

# ─── Evaluation ───────────────────────────────────────────────────────────────
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy : {acc*100:.2f}%")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# ─── Confusion Matrix ─────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap='Greens')
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(['Negative', 'Positive'])
ax.set_yticklabels(['Negative', 'Positive'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix')
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{cm[i,j]:,}', ha='center', va='center', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

# ─── Custom Prediction ────────────────────────────────────────────────────────
def predict_sentiment(text):
    cleaned    = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    proba      = model.predict_proba(vectorized)[0]
    label      = "Positive 😊" if prediction == 1 else "Negative 😞"
    confidence = proba[prediction] * 100
    print(f"Review    : {text[:80]}...")
    print(f"Sentiment : {label}")
    print(f"Confidence: {confidence:.1f}%\n")

predict_sentiment("This movie was absolutely amazing! I loved every moment of it.")
predict_sentiment("Terrible film. Complete waste of time and money.")
