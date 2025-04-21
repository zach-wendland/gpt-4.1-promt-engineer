from pydantic import Field
from pydantic_settings import BaseSettings
from typing import Optional
from enum import Enum

class PromptStyle(str, Enum):
    INSTRUCTIONAL = "Instructional"
    CREATIVE = "Creative"
    CONVERSATIONAL = "Conversational"
    TECHNICAL = "Technical"
    RESEARCH = "Research"

class Settings(BaseSettings):
    openai_api_key: Optional[str] = Field(None, env="OPENAI_API_KEY")
    model_name: str = Field("gpt-4", env="MODEL_NAME")
    max_tokens: int = Field(512, env="MAX_TOKENS")
    temperature: float = Field(0.7, env="TEMPERATURE")
    log_level: str = Field("INFO", env="LOG_LEVEL")

    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()