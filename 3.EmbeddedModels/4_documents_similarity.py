from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()
embedding = OpenAIEmbeddings(model="text-embedding-3-small")

documents = [
    "Artificial Intelligence is changing the world.",
    "Smartphones have become an essential part of daily life.",
    "What is your favorite subject in school?,"
    "How can technology improve classroom learning?",
    "Please visit the doctor if you feel unwell.",
    "Drink enough water every day.",
    "Wow, that was an amazing goal!",
    "Hurray, our team won the championship!",
    "If we plant more trees, the air will be cleaner.",
    "If people reduce plastic use, oceans will be safer."
]

query = "How can technology improve education?"

doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

similarities = cosine_similarity([query_embedding], doc_embeddings)[0]

print(similarities)

index, similarities = sorted(list(enumerate(similarities)), key=lambda x: x[1], reverse=True)

print(query)
print(documents[index])
print(f"Similarity score is: {similarities}")
