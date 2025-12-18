import numpy as np
import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# -----------------------------------------
# 1) Load Dataset
# -----------------------------------------
df = pd.read_csv("dataset/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv")

# Inspect columns
print(df.columns)

# Use the text and rating columns (may vary slightly based on this file)
df = df[['reviews.text', 'reviews.rating']]
df.dropna(inplace=True)
df = df.rename(columns={'reviews.text': 'review_text', 'reviews.rating': 'rating'})

# -----------------------------------------
# 2) Clean Text (NLP)
# -----------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)        # remove non-letters
    return text

df['clean_review'] = df['review_text'].apply(clean_text)

# Train-test split
X = df['clean_review']
y = df['rating']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------------------
# 3) ML Model (TF-IDF + Linear Regression)
# -----------------------------------------
tfidf = TfidfVectorizer(max_features=10000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

ml_model = LinearRegression()
ml_model.fit(X_train_tfidf, y_train)

ml_preds = ml_model.predict(X_test_tfidf)
ml_rmse = np.sqrt(mean_squared_error(y_test, ml_preds))
print("ML Model RMSE:", ml_rmse)

# -----------------------------------------
# 4) DL Model (LSTM)
# -----------------------------------------
tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

MAX_LEN = 100
X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN)
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN)

model = Sequential([
    Embedding(10000, 128, input_length=MAX_LEN),
    LSTM(128),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dense(1)   # regression output
])

model.compile(loss='mse', optimizer='adam')
model.summary()

model.fit(X_train_pad, y_train, epochs=5, batch_size=64, validation_split=0.2)

dl_preds = model.predict(X_test_pad)
dl_rmse = np.sqrt(mean_squared_error(y_test, dl_preds.flatten()))
print("DL Model RMSE:", dl_rmse)

# Save Model
model.save("model/rating_lstm_model.h5")

# -----------------------------------------
# 5) Predict Function
# -----------------------------------------
def predict_rating(review):
    review = clean_text(review)
    seq = tokenizer.texts_to_sequences([review])
    pad = pad_sequences(seq, maxlen=100)

    prediction = model.predict(pad)
    rating = prediction[0][0]

    return round(rating, 2)


# ---- TEST PREDICTIONS ----
print("\n--- Sample Predictions ---")
print("Review: Excellent product, very useful")
print("Predicted Rating:", predict_rating("Excellent product, very useful"))

print("\nReview: Worst experience ever")
print("Predicted Rating:", predict_rating("Worst experience ever"))


with open("results/output.txt", "w") as f:
    f.write("Customer Review Insight & Rating Prediction\n")
    f.write("ML Model RMSE: " + str(ml_rmse) + "\n")
    f.write("DL Model RMSE: " + str(dl_rmse) + "\n")
