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

def main():
    inputs = get_session_state()

    st.title("🧑‍💻 Prompt Engineer Agent")


    # Main form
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

    inputs['style'] = style
    inputs['context'] = context
    inputs['prompt'] = prompt

    st.markdown("---")
    st.subheader("Refined Prompt")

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
    else:
        if inputs.get('refined'):
            st.text_area(
                "",
                value=inputs['refined'],
                height=120,
                key="refined_output_persist"
            )
            if not inputs['refined'].startswith("Error:"):
                st.download_button(
                    "Download Refined Prompt",
                    inputs['refined'],
                    file_name="refined_prompt.txt",
                    mime="text/plain",
                    key="download_button_persist"
                )


if __name__ == "__main__":
    main()
