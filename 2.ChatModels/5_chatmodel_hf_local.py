from transformers import AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline
import os

# Set HuggingFace cache directory
os.environ['HF_HOME'] = 'D:/huggingface_cache'

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Use tokenizer to format chat-style prompt
prompt = tokenizer.apply_chat_template(
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of Bangladesh?"}
    ],
    tokenize=False,
    add_generation_prompt=True
)

# Load text generation pipeline
hf_pipeline = pipeline(
    task="text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    tokenizer=tokenizer,
    temperature=0.5,
    max_new_tokens=100
)

# Wrap into LangChain
llm = HuggingFacePipeline(pipeline=hf_pipeline)

# Invoke and print
response = llm.invoke(prompt)
print(response)
