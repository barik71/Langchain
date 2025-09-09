from langchain_community.document_loaders import TextLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",     
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                  
)
model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template = "write a summary of the following text in a concise way: {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

loader = TextLoader("PCA.txt", encoding="utf-8")
documents = loader.load()
# print(documents)

# To print only first document
print(documents[0])

chain = prompt | model | parser
result = chain.invoke({"text":documents[0].page_content})
print(result)


# print(documents[0].page_content)  # To print only content of the document
# print(documents[0].metadata)      # To print only metadata of the document
