from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableBranch,RunnablePassthrough,RunnableSequence

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",     
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                  
)
model = ChatHuggingFace(llm=llm)

def report_length(x):
    return len(x.split())

prompt1 = PromptTemplate(
    template="write a details report on {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template = 'summarize the following report in 5 line and word shoud be less than 100: {text}',
    input_variables=["text"]
)

parser = StrOutputParser()

report_gen_chain = RunnableSequence(prompt1, model, parser)  

final_report = RunnableBranch(
    (lambda x: report_length(x) > 100, RunnableSequence(prompt2, model, parser)),
    RunnablePassthrough()
)
final_chain = RunnableSequence(report_gen_chain, final_report)

result = final_chain.invoke({"topic":"russia ukraine war"})
print(result)
