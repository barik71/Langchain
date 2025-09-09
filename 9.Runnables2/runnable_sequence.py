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

prompt1 = PromptTemplate(
    template = "write a joke about {topic}",
    input_variables=["topic"]
)

parser = StrOutputParser()

prompt2 = PromptTemplate(
    template = "explain the following joke in a simple way: {joke}",
    input_variables=["joke"]
)

chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)
result = chain.invoke({"topic":"AI"})
print(result)

# LCEL 
# Here is the another way to declare sequential chain 
# chain = prompt1 | model | parser | prompt2 | model | parser
# much easier to read and understand