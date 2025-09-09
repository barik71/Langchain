# MMR is an information retriever algorithm designed to reduce redundancy in the retrieved results while maintaining high relevance to the query
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document


embedding = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

docs = [
    Document(page_content="sakib al hasan is a great all rounder of all time in cricket. we are proud of him."),
    Document(page_content="messi is the best football player in the world. he is a great player."),
    Document(page_content="ronaldo is a great football player. he is a good player."),
    Document(page_content="virat kohli is a great batsman. he is a great cricket player of india."),
    Document(page_content="virat kohli is a great batsman. he is a great cricket player of india."),
]

