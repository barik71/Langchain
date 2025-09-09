from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",     
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                  
)
model = ChatHuggingFace(llm=llm)

class Person(BaseModel):
    name: str = Field(description="The person's name")
    age: int = Field(gt = 18, description="The person's age")
    city: str = Field(description="The city where the person lives")

parson = PydanticOutputParser(pydantic_object=Person)

tempalte = PromptTemplate(
    template="give me the name , age , and city of a ficntional {place} person \n {format_instructions}",
    input_variables=['place'],
    partial_variables={"format_instructions":parson.get_format_instructions()}
)

prompt = tempalte.format(place="Bangladeshi")
result = model.invoke(prompt)
f_result = parson.parse(result.content) 
print(f_result)
# you can do data validation here