from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader

loader = DirectoryLoader(
    path= 'books',
    glob='**/*.pdf',
    loader_cls=PyPDFLoader
)

docs = loader.load()
print(len(docs))  # number of documents loaded
print(docs[0])  # print first document
print(docs[0].page_content)  # print content of the first document

# load vs lazy_load
# docs = loader.lazy_load()
# load() loads all documents into memory at once, while lazy_load() loads documents one at a time as they are needed, which can be more memory efficient for large datasets.
# we need to use load() when we want to process all documents at once and lazy_load() when we want to process documents one at a time to save memory.
# every loader class has both load() and lazy_load() methods.