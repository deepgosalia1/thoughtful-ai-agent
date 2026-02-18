"""
Centralised configuration for the Thoughtful AI Support Agent.

Every tuneable constant, path, response template, and UI string lives here
so that agent.py and app.py contain only logic.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────

KB_PATH = Path(__file__).parent / "knowledge_base.json"

# ── Matching parameters ───────────────────────────────────────────────────

SIMILARITY_THRESHOLD = 0.20
KEYWORD_BONUS_WEIGHT = 0.3

# ── Conversational token detection ────────────────────────────────────────
# Only messages with <= MAX_GREETING_WORDS are treated as pure greetings /
# farewells.  This prevents compound inputs like "thanks, tell me about EVA"
# from being swallowed.

MAX_GREETING_WORDS = 4

GREETINGS = frozenset(
    ["hi", "hello", "hey", "greetings", "good morning", "good afternoon", "good evening"]
)

FAREWELLS = frozenset(
    ["bye", "goodbye", "thanks", "thank you", "see you", "take care"]
)

# ── Response templates ────────────────────────────────────────────────────

EMPTY_INPUT_RESPONSE = (
    "It looks like your message was empty. "
    "Feel free to ask me anything about Thoughtful AI's healthcare automation agents!"
)

GREETING_RESPONSE = (
    "Hello! Welcome to Thoughtful AI support.\n\n"
    "I can help you learn about our AI-powered healthcare automation agents:\n\n"
    "- **EVA** \u2014 Eligibility Verification\n"
    "- **CAM** \u2014 Claims Processing\n"
    "- **PHIL** \u2014 Payment Posting\n\n"
    "What would you like to know?"
)

FAREWELL_RESPONSE = (
    "You\u2019re welcome! If you have more questions in the future, "
    "don\u2019t hesitate to reach out. Have a great day!"
)

STATIC_FALLBACK_RESPONSE = (
    "I don\u2019t have specific information on that topic, but I\u2019m happy to "
    "help with questions about **Thoughtful AI\u2019s healthcare automation agents**:\n\n"
    "- **EVA** \u2014 Eligibility Verification Agent\n"
    "- **CAM** \u2014 Claims Processing Agent\n"
    "- **PHIL** \u2014 Payment Posting Agent\n"
    "- General benefits and capabilities of Thoughtful AI\n\n"
    "Feel free to ask about any of these!"
)

ERROR_RESPONSE = (
    "I'm sorry, something went wrong while processing your request. "
    "Please try again or rephrase your question."
)

# ── LLM fallback (optional — only used when openai is installed + keyed) ─

LLM_MODEL = "gpt-4o-mini"
LLM_MAX_TOKENS = 256
LLM_TEMPERATURE = 0.7
LLM_SYSTEM_PROMPT = (
    "You are a helpful customer-support assistant for Thoughtful AI, "
    "a company that builds AI-powered healthcare automation agents. "
    "Be concise, friendly, and professional. If the question is "
    "unrelated to Thoughtful AI, answer briefly and suggest the user "
    "ask about Thoughtful AI's products."
)

# ── UI constants ──────────────────────────────────────────────────────────

CHAT_EXAMPLES = [
    "What does the eligibility verification agent (EVA) do?",
    "Tell me about Thoughtful AI's Agents",
    "How does the payment posting agent work?",
    "What are the benefits of using Thoughtful AI?",
    "What does CAM do?",
]

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');

.gradio-container {
    max-width: 850px !important;
    margin: 0 auto !important;
    font-family: 'DM Sans', sans-serif !important;
}
.header-bar {
    text-align: center;
    padding: 1.25rem 1rem 0.5rem;
}
.header-bar h1 {
    font-size: 1.6rem;
    font-weight: 700;
    color: #0f766e;
    margin: 0 0 0.25rem;
}
.header-bar p {
    color: #64748b;
    font-size: 0.92rem;
    margin: 0;
}
.badge-row {
    display: flex;
    gap: 0.5rem;
    justify-content: center;
    margin-top: 0.65rem;
    flex-wrap: wrap;
}
.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
    background: #f0fdfa;
    color: #0f766e;
    border: 1px solid #ccfbf1;
}
.footer-note {
    text-align: center;
    font-size: 0.75rem;
    color: #94a3b8;
    padding: 0.25rem 0 0.75rem;
}
"""
