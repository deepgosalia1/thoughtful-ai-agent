"""
Thoughtful AI Customer Support Chat Interface
Web-based chat UI powered by Gradio 6.
"""

from __future__ import annotations

import logging
import os

import gradio as gr

from agent import ThoughtfulAgent
from config import CHAT_EXAMPLES, CUSTOM_CSS, ERROR_RESPONSE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-20s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


def _create_agent() -> ThoughtfulAgent:
    """Factory that isolates construction failures so the module still imports."""
    try:
        return ThoughtfulAgent()
    except Exception:
        logger.exception("Failed to initialize ThoughtfulAgent")
        raise


agent = _create_agent()


def respond(message: str, history: list[dict]) -> str:
    """Process a user message and return the agent's response.

    Wraps the agent call in a try/except so that an unexpected exception
    surfaces as a friendly chat message rather than a raw traceback.
    """
    try:
        return agent.get_response(message)
    except Exception:
        logger.exception("Unhandled error in respond()")
        return ERROR_RESPONSE


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
theme = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="neutral",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("DM Sans"),
    font_mono=gr.themes.GoogleFont("JetBrains Mono"),
)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
with gr.Blocks(title="Thoughtful AI Support") as demo:
    gr.HTML(
        """
        <div class="header-bar">
            <h1>Thoughtful AI Support Agent</h1>
            <p>Your AI assistant for healthcare automation questions</p>
            <div class="badge-row">
                <span class="badge">&#x1F916; EVA &mdash; Eligibility</span>
                <span class="badge">&#x1F4CB; CAM &mdash; Claims</span>
                <span class="badge">&#x1F4B3; PHIL &mdash; Payments</span>
            </div>
        </div>
        """
    )

    chatbot = gr.Chatbot(
        height=450,
        placeholder=(
            "<strong>Ask me anything about Thoughtful AI</strong><br>"
            'Try: <em>"What does EVA do?"</em>'
        ),
        avatar_images=(
            None,
            "https://ui-avatars.com/api/?name=T+AI&background=0d9488&color=fff&size=64&bold=true",
        ),
        layout="bubble",
        buttons=["copy"],
    )

    gr.ChatInterface(
        fn=respond,
        chatbot=chatbot,
        textbox=gr.Textbox(
            placeholder="Type your question about Thoughtful AI\u2026",
            container=False,
            scale=7,
        ),
        examples=CHAT_EXAMPLES,
    )

    gr.HTML('<p class="footer-note">Powered by Thoughtful AI &bull; Healthcare Automation</p>')


if __name__ == "__main__":
    is_replit = os.environ.get("REPL_ID") is not None
    demo.launch(
        theme=theme,
        css=CUSTOM_CSS,
        server_name="0.0.0.0" if is_replit else "127.0.0.1",
        server_port=7860,
    )
