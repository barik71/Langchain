from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence, RunnableParallel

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
    template = "generate a tweet about {topic}",
    input_variables=["topic"]
)
prompt2 = PromptTemplate(
    template = "generate a linkdin post about {topic}",
    input_variables=["topic"]
)
parser = StrOutputParser()

chain = RunnableParallel({
    'tweet': RunnableSequence(prompt1, model, parser),
    'linkdin': RunnableSequence(prompt2, model, parser)
})
result = chain.invoke({"topic":"AI"})
print(result['tweet'])
print(result['linkdin'])