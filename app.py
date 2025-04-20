import asyncio
from loguru import logger
import streamlit as st
from src.config import PromptStyle, settings
from src.prompt_service import PromptService, PromptEngineeringError

# Configure logging
logger.add("app.log", rotation="500 MB", retention="10 days", level="INFO")

# Page config
st.set_page_config(
    page_title="Prompt Engineer Agent",
    page_icon="🧑‍💻",
    layout="wide"
)

# Session state management
def get_session_state():
    if 'inputs' not in st.session_state:
        st.session_state['inputs'] = {
            'api_key': settings.openai_api_key or '',
            'style': PromptStyle.INSTRUCTIONAL,
            'context': '',
            'prompt': '',
            'refined': ''
        }
    return st.session_state['inputs']

async def refine_prompt_async(api_key: str, style: PromptStyle, context: str, prompt: str) -> str:
    try:
        service = PromptService(api_key)
        return await service.refine_prompt(prompt, style, context)
    except PromptEngineeringError as e:
        logger.error(f"Prompt engineering error: {str(e)}")
        return f"Error: {str(e)}"
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return f"An unexpected error occurred. Please try again later."

def main():
    inputs = get_session_state()

    st.title("🧑‍💻 Prompt Engineer Agent")


    # Main form
    with st.form("prompt_form"):
        api_key = st.text_input(
            "OpenAI API Key", 
            type="password",
            value=inputs['api_key'],
            help="Your API key will not be stored or shared"
        )
        
        style = st.selectbox(
            "Prompt Style",
            options=[style.value for style in PromptStyle],
            index=[style.value for style in PromptStyle].index(inputs['style'])
        )
        
        context = st.text_area(
            "Context or Goal",
            value=inputs['context'],
            height=80,
            help="Provide additional context to guide the prompt refinement"
        )
        
        prompt = st.text_area(
            "Initial Prompt to Refine",
            value=inputs['prompt'],
            height=80
        )
        
        submitted = st.form_submit_button("Submit")

    # Updated session state w/ refined prompt
    inputs['api_key'] = api_key
    inputs['style'] = style
    inputs['context'] = context
    inputs['prompt'] = prompt

    st.markdown("---")
    st.subheader("Refined Prompt")

    if submitted:
        if not api_key:
            st.warning("Please enter your OpenAI API key.")
            return
        if not prompt.strip():
            st.warning("Please enter an initial prompt to refine.")
            return

        with st.spinner("Refining your prompt..."):
            refined = asyncio.run(refine_prompt_async(
                api_key,
                PromptStyle(style),
                context,
                prompt
            ))
            
        inputs['refined'] = refined
        st.session_state['inputs'] = inputs
        
        if not refined.startswith("Error"):
            st.success("Prompt refined successfully!")
            
        st.text_area(
            "",
            value=refined,
            height=120,
            key="refined_output"
        )
        
        if refined and not refined.startswith("Error"):
            st.download_button(
                "Download Refined Prompt",
                refined,
                file_name="refined_prompt.txt",
                mime="text/plain"
            )
    else:
        if inputs.get('refined'):
            st.text_area(
                "",
                value=inputs['refined'],
                height=120,
                key="refined_output"
            )
            st.download_button(
                "Download Refined Prompt",
                inputs['refined'],
                file_name="refined_prompt.txt",
                mime="text/plain"
            )

if __name__ == "__main__":
    main()
