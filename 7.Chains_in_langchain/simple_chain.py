from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",     
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                  
)
model = ChatHuggingFace(llm=llm)

# 1st prompt template
template1 = PromptTemplate(
    template="write a details report about {topic}",
    input_variables=["topic"]
)

# 2nd prompt template
template2 = PromptTemplate(
    template = "write a 5 line summary on the following text . {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic":"black hole"})

print(result)