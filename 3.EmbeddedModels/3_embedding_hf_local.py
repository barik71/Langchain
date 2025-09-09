from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

document = [
    "my country is bangladesh",
    "my city is dhaka",
    "i love my country and my city"
]
vector = embedding.embed_documents(document)

print(str(vector))