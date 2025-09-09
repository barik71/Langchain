from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",     
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                  
)
model = ChatHuggingFace(llm=llm)
parser = JsonOutputParser()

tempalte = PromptTemplate(
    template="give me the name , age , and city of a ficntional person \n {format_instructions}",
    input_variables=[],
    partial_variables={"format_instructions":parser.get_format_instructions()}
)

prompt = tempalte.format()

result = model.invoke(prompt)
f_result = parser.parse(result.content)
print(f_result)

# another way to use parser
# chain = tempalte | model | parser   
# result = chain.invoke({})
# print(result)