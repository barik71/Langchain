from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",     # start small; swap to 120b later
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                   # let HF pick an available provider
)

chat = ChatHuggingFace(llm=llm)

result = chat.invoke("what is the capital of Bangladesh?")
print(result.content)
