from langchain_community.document_loaders import WebBaseLoader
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
    template = "Answer the following question \n{question} form the given text : \n{text}",
    input_variables=["question","text"]
)

url = "https://www.amazon.com/Braided-Stretchy-Compatible-Elastic-Wristbands/dp/B0BR93H51V/?_encoding=UTF8&pd_rd_w=CbaKX&content-id=amzn1.sym.8e041ff8-1cb0-474d-a9c0-29499549f346%3Aamzn1.symc.abfa8731-fff2-4177-9d31-bf48857c2263&pf_rd_p=8e041ff8-1cb0-474d-a9c0-29499549f346&pf_rd_r=BQD7JG6R4E61BTQY0JS5&pd_rd_wg=aZLel&pd_rd_r=0f23f66d-adfe-4807-9c03-67e48d36f7f5&ref_=pd_hp_d_btf_ci_mcx_mr_ca_id_hp_d&th=1"
loader = WebBaseLoader(url)

text = loader.load()

parser = StrOutputParser()
chain = prompt | model | parser
result = chain.invoke({"question":"What is the product about?","text":text[0].page_content})
print(result)