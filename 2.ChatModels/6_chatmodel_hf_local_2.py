from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os

# Set the Hugging Face cache directory
os.environ['HF_HOME'] = 'D:/huggingface_cache'

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

llm = HuggingFacePipeline.from_model_id(
    model_id=model_id,
    task='text-generation',
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=200
    )
)

# ✅ Explicitly pass model_id here
chat_model = ChatHuggingFace(llm=llm, model_id=model_id)

result = chat_model.invoke("tell me something about bangladesh?")
print(result.content)
