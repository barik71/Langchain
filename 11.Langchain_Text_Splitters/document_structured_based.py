# when our document dont have plain text structure like pdf, word,html etc we use structured based text splitter
#like html tags,code blocks etc

from langchain.text_splitter import RecursiveCharacterTextSplitter, Language

text = """# Install dependencies first (uncomment and run these in your environment if needed)
# !pip install snscrape transformers torch pandas

import snscrape.modules.twitter as sntwitter
import pandas as pd
from transformers import pipeline

# -------------------------------
# 1. Scrape Tweets using snscrape
# -------------------------------
query = "AI OR artificial intelligence"  # replace with your keyword/brand name
max_tweets = 50

tweets = []
for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
    if i >= max_tweets:
        break
    tweets.append([tweet.date, tweet.user.username, tweet.content])

df = pd.DataFrame(tweets, columns=["Date", "User", "Tweet"])
print("Sample Tweets:")
print(df.head())

# -------------------------------
# 2. Sentiment Analysis (HuggingFace)
# -------------------------------
# Load sentiment pipeline
sentiment_model = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment")

# Run sentiment analysis on each tweet
results = []
for text in df["Tweet"]:
    try:
        res = sentiment_model(text[:512])  # trim text to 512 tokens (model limit)
        results.append(res[0]["label"])
    except:
        results.append("ERROR")

df["Sentiment"] = results

# -------------------------------
# 3. Summarize Results
# -------------------------------
print("\nSentiment Counts:")
print(df["Sentiment"].value_counts())

# Save to CSV for further analysis
df.to_csv("sentiment_results.csv", index=False)
print("\nResults saved to sentiment_results.csv")
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=300, # size of each chunk
    chunk_overlap=0 # number of overlapping characters between chunks (default is 0) but generally we use 10-20
)

chunks = splitter.split_text(text) # for splitting plain text
print(chunks[0])
print(len(chunks))  # number of chunks created
print(len(chunks))  # number of chunks created