from dotenv import load_dotenv
from langchain_groq import ChatGroq
import config

load_dotenv()  # reads GROQ_API_KEY from .env


def get_llm(json_mode=False):
    return ChatGroq(
        model=config.LLM_MODEL,
        temperature=0,
        max_tokens=1500,
        reasoning_effort="low",
        max_retries=6,  # waits and retries when rate limited
        model_kwargs={"response_format": {"type": "json_object"}} if json_mode else {},
    )
