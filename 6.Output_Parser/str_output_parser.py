from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",     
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

promt1 = template1.invoke({"topic":"black hole"})
result1 = model.invoke(promt1)

prompt2 = template2.invoke({"text":result1.content})
result2 = model.invoke(prompt2)

print(result2.content)