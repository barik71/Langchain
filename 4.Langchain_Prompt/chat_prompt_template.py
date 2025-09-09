from langchain.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

chat_template = ChatPromptTemplate([
    ('system','you  are a helpful {domain} expert.'),
    ('human','explain in simple terms, what is :{topic}')
])

prompt = chat_template.invoke({
    "domain": "Cricket",
    "topic": "Leg Glance"
})
print(prompt)