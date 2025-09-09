# here split the text based on semantic meaning

from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

text_splitter = SemanticChunker(
    OpenAIEmbeddings(), breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)

text = """LangChain is a framework for developing applications powered by language models. It can be used for chatbots, Generative Question-Answering (GQA), summarization, and much more. It provides a standard interface for all LLMs, as well as a core set of modules that can be used to build applications. The core modules include prompt management, memory management, and agent management. LangChain also provides integrations with other popular libraries such as Hugging Face, OpenAI, and Cohere."""

docs = text_splitter.create_documents([text])
print(docs)
print(len(docs))  # number of chunks created
print(docs[0].page_content)  # content of the first chunk