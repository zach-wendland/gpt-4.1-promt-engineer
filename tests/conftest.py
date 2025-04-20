import pytest
from src.config import Settings

@pytest.fixture
def mock_settings():
    return Settings(
        openai_api_key="test-api-key",
        model_name="gpt-4",
        max_tokens=512,
        temperature=0.7
    )