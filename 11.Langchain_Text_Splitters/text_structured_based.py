# we use number of separators to split the text
# most uses for text splitting
# \n\n for paragraphs
# \n for lines
# " " for space
# "" for character

from langchain.text_splitter import RecursiveCharacterTextSplitter

text = """LangChain is a framework for developing applications powered by language models. It can be used for chatbots, Generative Question-Answering (GQA), summarization, and much more."""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100, # size of each chunk
    chunk_overlap=0, # number of overlapping characters between chunks (default is 0) but generally we use 10-20
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_text(text) # for splitting plain text

print(chunks)
print(len(chunks))  # number of chunks created

