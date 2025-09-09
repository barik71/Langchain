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

vectorstore.get(include=["embeddings","metadatas", "documents"])

vectorstore.similarity_search(
    query="who is the best football player?",
    k = 2
)

vectorstore.similarity_search_with_score(    
    query="who is the best football player?",
    k = 2
)

vectorstore.similarity_search_with_score(
    query="",
    k = 2,
    filter={"team": "argentina"}
)

updated_doc2 = Document(
    page_content="messi is the best football player in the world. he is a great player and a good human being.",
    metadata={"team": "argentina", "player": "messi"}
)

vectorstore.update_documents(ids = ["5f7576bc-f585-4ccf-8ceb-2382aa2fefd5"], documents = [updated_doc2])
vectorstore.get(include=["embeddings","metadatas", "documents"])

# You would typically need to retrieve the IDs based on the filter first
# For demonstration, I'll hardcode the ID of the document with player 'ronaldo'
# In a real application, you would query the vectorstore to get the ID
ronaldo_doc_id = "e60ce03c-2391-41b4-a682-354f3ef8e9f4"

vectorstore.delete(ids=[ronaldo_doc_id])
vectorstore.get(include=["embeddings","metadatas", "documents"])

 