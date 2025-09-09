from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model = 'text-embedding-3-small', dimensions= 32) # defult dimensions is 1536 for small model

document = [
    "my country is bangladesh",
    "my city is dhaka",
    "i love my country and my city"
]

result = embedding.embed_documents(document)

print(str(result))
# here split the text based on semantic meaning