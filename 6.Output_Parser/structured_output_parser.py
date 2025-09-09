from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser,ResponseSchema

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",     
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                  
)
model = ChatHuggingFace(llm=llm)

schema = [
    ResponseSchema(name = 'fact_1', description="a interesting fact"),
    ResponseSchema(name = 'fact_2', description="another interesting fact"),
    ResponseSchema(name = 'fact_3', description="one more interesting fact")
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template="give me 3 intersting facts about {topic} \n {format_instructions}",
    input_variables=["topic"],
    partial_variables={"format_instructions":parser.get_format_instructions()}
)

prompt = template.format(topic="space")

result = model.invoke(prompt)
f_result = parser.parse(result.content)
print(f_result)

# you can not do data validation here . it only can give structure to the output
# for example if the model gives only 2 facts instead of 3 it will not raise any error