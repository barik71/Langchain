from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",     
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                  
)
model1 = ChatHuggingFace(llm=llm)
llm2 = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",     
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                  
)
model2 = ChatHuggingFace(llm=llm2)

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="The sentiment of the text")

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template = "classify the sentiment of the following text as positive, negative: \n{feedback} \n {format_instructions}",
    input_variables=["feedback"],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)

parser = StrOutputParser()

classifier_chain = prompt1 | model1 | parser2

prompt2 = PromptTemplate(
    template = "write a appropriate response to this positive feedbaxk . \n {feedback}",
    input_variables=["feedback"]
)

prompt3 = PromptTemplate(
    template = "write a appropriate response to this negative feedbaxk . \n {feedback}",
    input_variables=["feedback"]
)

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive' , prompt2 | model2 | parser),
    (lambda x:x.sentiment == 'negative' , prompt3 | model2 | parser),
    RunnableLambda(lambda x: "could not find sentiment")
)

chain = classifier_chain | branch_chain
result = chain.invoke({'feedback': "this is the worst course i have ever taken"})

print(result)

chain.get_graph().print_ascii()