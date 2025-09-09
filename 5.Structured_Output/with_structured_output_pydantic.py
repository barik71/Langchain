## Pydantic model is not supported in huggingface yet like Chatopenai does . so we need to use TypedDict for structured output while using Huggingface models.

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from typing_extensions import TypedDict, Annotated, Optional, Literal
from pydantic import BaseModel, Field

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",     # start small; swap to 120b later
    task="text-generation",
    temperature=0.7,
    max_new_tokens=128,
    provider="auto"                   # let HF pick an available provider
)

model = ChatHuggingFace(llm=llm)

class Review(BaseModel):

    key_themes: list[str] = Field(description="List of key themes in the review")
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["pos", "neg"] = Field(description="Return sentiment of the review either negative, positive or neutral")
    pros: Optional[list[str]] = Field(default=None, description="List of pros in the review")
    cons: Optional[list[str]] = Field(default=None, description="List of cons in the review")
    name: Optional[str] = Field(default=None, description="Name of the reviewer")
    
structured_model = model.with_structured_output(Review)

result = structured_model.invoke("""I recently purchased the Apple Watch Ultra 2 at a fantastic price, and it’s exceeded all my expectations! The rugged black titanium build feels incredibly premium, and the 49mm display is bright, crisp, and perfect for outdoor use. I’ve had zero issues with performance—everything from the S9 chip to the precision GPS and Action Button works flawlessly. The battery life is a standout, lasting nearly three days with regular use, including workouts and sleep tracking, which is way better than I anticipated. For the price, this watch delivers unmatched durability, versatility, and smartwatch features. It’s been a game-changer for my fitness routine and daily life—highly recommend!""")

print(result)