from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document

embedding = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

#documents that we will store
doc1 = Document(
    page_content="sakib al hasan is a great all rounder of all time in cricket. we are proud of him.",
    metadata={"team": "bangladesh", "player": "sakib al hasan"}
)
doc2 = Document(
    page_content="messi is the best football player in the world. he is a great player.",
    metadata={"team": "argentina", "player": "messi"}
)
doc3 = Document(
    page_content="ronaldo is a great football player. he is a good player.",
    metadata={"team": "portugal", "player": "ronaldo"}
)
doc4 = Document(
    page_content="virat kohli is a great batsman. he is a great cricket player of india.",
    metadata={"team": "india", "player": "virat kohli"}
)
doc5 = Document(
    page_content="tamim iqbal is a great batsman of bangladesh. he is a good player.",
    metadata={"team": "bangladesh", "player": "tamim iqbal"}
)

docs = [doc1, doc2, doc3, doc4, doc5]

vectorstore = Chroma(
    embedding_function=embedding,
    persist_directory="./chroma_db",
    collection_name="sports"
)

vectorstore.add_documents(docs)   # store the documents

retriver = vectorstore.as_retriever(search_kwargs = {'k':2})

query = "who is the best football player of all time ?"

result = retriver.invoke(query)

for i,doc in enumerate(result):
    print(f"\n---result{i+1}")
    print(f"content:\n{doc.page_content}")