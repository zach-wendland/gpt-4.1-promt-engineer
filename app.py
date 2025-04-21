import asyncio
from loguru import logger
import streamlit as st
from agents.prompt_refiner_agent.src.config import PromptStyle, settings
from agents.prompt_refiner_agent.src.prompt_service import PromptService, PromptEngineeringError

# Configure logging
logger.add("app.log", rotation="500 MB", retention="10 days", level="INFO")

# Page config
st.set_page_config(
    page_title="AI Agents Portfolio",
    page_icon="🤖",
    layout="wide"
)

# Sidebar navigation
def sidebar_nav():
    with st.sidebar:
        st.title("🤖 AI Agents")
        selected = st.radio(
            "Select an Agent",
            ["Home", "Prompt Refiner", "Code Generator", "Text Summarizer", "Image Prompt Generator"]
        )
        return selected

def home_page():
    st.title("Welcome to Zach's AI Agent Portfolio")
    st.markdown("""
    This portfolio showcases various AI-powered agents designed to assist with different tasks.
    Select an agent from the sidebar to get started!
    
    ### Available Agents:
    - **Prompt Refiner**: Optimize your AI prompts for better results
    - **Code Generator**: Generate code snippets and boilerplate
    - **Text Summarizer**: Create concise summaries of long text
    - **Image Prompt Generator**: Create effective prompts for image generation
    """)

# Session state management
def get_session_state():
    if 'inputs' not in st.session_state:
        st.session_state['inputs'] = {
            'style': PromptStyle.INSTRUCTIONAL,
            'context': '',
            'prompt': '',
            'refined': ''
        }
    return st.session_state['inputs']

async def refine_prompt_async(style: PromptStyle, context: str, prompt: str) -> str:
    try:
        service = PromptService()
        if not service.api_key:
             raise PromptEngineeringError("OpenAI API key not found in environment variables.")
        return await service.refine_prompt(prompt, style, context)
    except PromptEngineeringError as e:
        logger.error(f"Prompt engineering error: {str(e)}")
        if "environment variables" in str(e):
            return "Error: OpenAI API key is not configured on the server."
        return f"Error: {str(e)}"
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return f"An unexpected error occurred. Please try again later."

def prompt_refiner_page():
    inputs = get_session_state()
    
    st.title("🧑‍💻 Prompt Refiner Agent")
    
    with st.form("prompt_form"):
        style = st.selectbox(
            "Prompt Style",
            options=[style.value for style in PromptStyle],
            index=[style.value for style in PromptStyle].index(inputs.get('style', PromptStyle.INSTRUCTIONAL))
        )

        context = st.text_area(
            "Context or Goal",
            value=inputs.get('context', ''),
            height=80,
            help="Provide additional context to guide the prompt refinement"
        )

        prompt = st.text_area(
            "Initial Prompt to Refine",
            value=inputs.get('prompt', ''),
            height=80
        )

        submitted = st.form_submit_button("Submit")
        
    if submitted:
        if not prompt.strip():
            st.warning("Please enter an initial prompt to refine.")
            inputs['refined'] = ''
            st.session_state['inputs'] = inputs
            st.rerun()
            return

        with st.spinner("Refining your prompt..."):
            refined = asyncio.run(refine_prompt_async(
                PromptStyle(style),
                context,
                prompt
            ))

        inputs['refined'] = refined
        st.session_state['inputs'] = inputs

        if refined.startswith("Error:"):
            st.error(refined)
        else:
            st.success("Prompt refined successfully!")

        st.text_area(
            "",
            value=refined,
            height=120,
            key="refined_output"
        )

        if refined and not refined.startswith("Error:"):
            st.download_button(
                "Download Refined Prompt",
                refined,
                file_name="refined_prompt.txt",
                mime="text/plain"
            )

def placeholder_page(agent_name: str):
    st.title(f"{agent_name} Agent")
    st.info("This agent is under development. Stay tuned for updates!")

def main():
    selected = sidebar_nav()
    
    if selected == "Home":
        home_page()
    elif selected == "Prompt Refiner":
        prompt_refiner_page()
    elif selected == "Code Generator":
        placeholder_page("Code Generator")
    elif selected == "Text Summarizer":
        placeholder_page("Text Summarizer")
    elif selected == "Image Prompt Generator":
        placeholder_page("Image Prompt Generator")

if __name__ == "__main__":
    main()
