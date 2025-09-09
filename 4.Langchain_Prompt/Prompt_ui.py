from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate,load_prompt

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",     # start small; swap to 120b later
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                   # let HF pick an available provider
)
model = ChatHuggingFace(llm=llm)

st.header("Research Assistant")
paper_input = st.text_input("Name of the paper:")
style_input = st.text_input("Select explanation style:")
length_input = st.text_input("Select explanation length:")

if not paper_input or not style_input or not length_input:
    st.warning("Please fill in all fields to get a summary.")

# template
template = load_prompt("template.json")

# file the placeholders with user input

prompt = template.invoke(
    {
        "paper_input": paper_input,
        "style_input": style_input,
        "length_input": length_input
    }
)

if st.button("Summarize"):
    result = model.invoke(prompt)
    st.write(result.content)
