from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("principal_components.pdf")
docs = loader.load()

# text = """LangChain is a framework for developing applications powered by language models. It can be used for chatbots, Generative Question-Answering (GQA), summarization, and much more."""

splitter = CharacterTextSplitter(
    chunk_size=200, # size of each chunk
    chunk_overlap=0, # number of overlapping characters between chunks (default is 0) but generally we use 10-20
    separator="" # separator to use for splitting (default is "\n\n"
)

# result = splitter.split_text(text) # for splitting plain text

result = splitter.split_documents(docs)  # for splitting documents;

print((result[68].page_content))  # print the content of the 69th chunk