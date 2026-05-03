import pandas as pd
import re
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("twitter_training.csv")

# Show columns (IMPORTANT)
print("Columns in dataset:", df.columns)

# =========================
# AUTO DETECT TEXT COLUMN
# =========================
possible_columns = ['text', 'Text', 'tweet', 'Tweet', 'content', 'Content']

text_column = None
for col in possible_columns:
    if col in df.columns:
        text_column = col
        break

# If still not found → take last column
if text_column is None:
    text_column = df.columns[-1]

print("Using column:", text_column)

# =========================
# Clean text
# =========================
def clean_text(text):
    text = re.sub(r'http\S+', '', str(text))
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    return text

df['clean_text'] = df[text_column].apply(clean_text)

# =========================
# Sentiment Analysis
# =========================
def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity == 0:
        return "Neutral"
    else:
        return "Negative"

df['Predicted_Sentiment'] = df['clean_text'].apply(get_sentiment)

# =========================
# Output
# =========================
print("\nSample Results:\n")
print(df[[text_column, 'Predicted_Sentiment']].head())

# =========================
# Visualization
# =========================
sns.countplot(x='Predicted_Sentiment', data=df)
plt.title("Sentiment Distribution")
plt.show()