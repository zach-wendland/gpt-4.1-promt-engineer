import pytest
from unittest.mock import patch, AsyncMock, MagicMock
from src.prompt_service import PromptService, PromptEngineeringError
from src.config import PromptStyle, Settings  # Import Settings

@pytest.fixture
def mock_openai_response():
    # Mock the structure returned by client.chat.completions.create
    mock_choice = MagicMock()
    mock_choice.message = MagicMock()
    mock_choice.message.content = 'Refined test prompt'
    
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    return mock_response

@pytest.mark.asyncio
async def test_prompt_service_initialization_no_key():
    """Test that initialization fails if no API key is provided or found in settings."""
    # Patch the settings object used by PromptService to ensure no key is present
    with patch('src.prompt_service.settings', Settings(openai_api_key=None)):
        with pytest.raises(PromptEngineeringError, match="OpenAI API key is required"):
            PromptService(api_key=None)

@pytest.mark.asyncio
async def test_prompt_service_initialization_with_key():
    """Test successful initialization with an API key."""
    service = PromptService(api_key="test-key")
    assert service.api_key == "test-key"
    # You might want to also check openai.api_key if needed, potentially patching openai

@pytest.mark.asyncio
async def test_refine_prompt_success(mock_openai_response):
    # Patch the create method on the *instance* of the client
    with patch('src.prompt_service.AsyncOpenAI.chat.completions.create', new_callable=AsyncMock) as mock_create:
        mock_create.return_value = mock_openai_response
        service = PromptService(api_key="test-key")
        result = await service.refine_prompt(
            prompt="Test prompt",
            style=PromptStyle.TECHNICAL,
            context="Test context"
        )
        assert result == "Refined test prompt"
        # Check if the mock was called correctly
        mock_create.assert_awaited_once() 

@pytest.mark.asyncio
async def test_refine_prompt_api_error():
    # Patch the create method on the *instance* of the client
    with patch('src.prompt_service.AsyncOpenAI.chat.completions.create', new_callable=AsyncMock) as mock_create:
        # Simulate an OpenAIError (or a generic Exception if preferred)
        mock_create.side_effect = Exception("Simulated API Error") 
        service = PromptService(api_key="test-key")
        with pytest.raises(PromptEngineeringError, match="Simulated API Error"):
            await service.refine_prompt(
                prompt="Test prompt",
                style=PromptStyle.TECHNICAL,
                context="Test context"
            )
        # Check if the mock was called
        mock_create.assert_awaited_once()