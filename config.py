import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

LANGSMITH_DEFAULTS = {
    "LANGSMITH_TRACING": "true" if os.getenv("LANGSMITH_API_KEY") else "false",
    "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
    "LANGSMITH_AGENT_ID": "learning-agent",
    "LANGSMITH_AGENT_ENVIRONMENT": "local",
    "LANGSMITH_HIDE_INPUTS": "true",
    "LANGSMITH_HIDE_OUTPUTS": "true",
}
for key, value in LANGSMITH_DEFAULTS.items():
    os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str


settings = Settings(
    llm_base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
    llm_api_key=os.getenv("LLM_API_KEY", ""),
    llm_model=os.getenv("LLM_MODEL", ""),
)
