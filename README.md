# Thoughtful AI Customer Support Agent

A conversational AI support agent that answers questions about Thoughtful AI's healthcare automation platform. Built with **Python**, **Gradio**, and **scikit-learn**.

**No API keys or LLM required.** The agent runs entirely offline using TF-IDF similarity matching. An optional OpenAI integration is available for answering out-of-scope questions, but is not needed to run the app.

---

## Live Demo

> **[Try it on Replit](https://replit.com/)** — click the green **Run** button to start the app.

---

## Features

- **Intelligent Matching** — TF-IDF cosine similarity with keyword boosting finds the best answer from a curated knowledge base, even for paraphrased questions.
- **Optional LLM Fallback** — When an `OPENAI_API_KEY` is set, out-of-scope questions route to GPT-4o-mini. Without a key the agent degrades gracefully to a static fallback.
- **Conversational UX** — Handles greetings, farewells, and compound messages (e.g. "thanks, what does EVA do?" correctly answers the question instead of treating it as a farewell).
- **Web Chat Interface** — Polished Gradio UI with clickable examples, branded teal theme, bubble layout, and copy-to-clipboard.
- **Robust Error Handling** — Try/except boundaries around matching and LLM pipelines; friendly error messages instead of raw tracebacks.
- **Structured Logging** — Every query logs the matched question, similarity score, and threshold decision.
- **Tested** — 33 pytest cases covering exact matches, paraphrases, fallback, greetings, compound messages, and edge cases.

## Architecture

```
config.py            — All constants, thresholds, response templates, and UI strings
knowledge_base.json  — Predefined Q&A data (decoupled from code)
agent.py             — Core agent logic (TF-IDF matching, keyword boost, LLM fallback)
app.py               — Gradio web interface (theme, layout, error boundary)
test_agent.py        — Pytest test suite (33 tests)
requirements.txt     — Runtime dependencies
.replit / replit.nix  — Replit deployment configuration
```

### How Matching Works

1. The user's question is vectorized with **TF-IDF** (bigrams, English stop-word removal).
2. **Cosine similarity** is computed against all pre-indexed knowledge-base questions.
3. A **keyword bonus** (configurable weight) rewards exact keyword overlap for short queries (e.g. just "EVA").
4. If the combined score exceeds the **similarity threshold**, the matched answer is returned.
5. Otherwise, the agent tries the **OpenAI LLM fallback** (if configured).
6. If the LLM is unavailable or fails, a **static fallback** lists supported topics.

### Design Decisions

| Decision | Rationale |
| --- | --- |
| TF-IDF over embeddings | No external API needed; fast; sufficient for a small KB |
| Centralised `config.py` | All constants in one place; agent and UI files contain only logic |
| Knowledge base in JSON | Separates data from logic; easy to update without touching Python |
| Short-message gate for greetings | Prevents "thanks, what does EVA do?" from being treated as a farewell |
| Optional LLM fallback | Meets the spec requirement for "generic LLM responses" without forcing an API key |

## Quick Start

### Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/thoughtful-ai-agent.git
cd thoughtful-ai-agent

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # macOS / Linux
venv\Scripts\activate      # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch
python app.py
```

Open **http://localhost:7860** in your browser. That's it — no API keys needed.

### Run on Replit

1. Import this repository into a new Replit project.
2. Click **Run**. Replit will install dependencies and start the app automatically.
3. The app will be available at the URL shown in the Replit webview.

### Enable LLM Fallback (Optional)

If you want out-of-scope questions answered by an LLM:

```bash
pip install openai

# Set your API key
export OPENAI_API_KEY="sk-..."     # macOS / Linux
set OPENAI_API_KEY=sk-...          # Windows

python app.py
```

On Replit, add `OPENAI_API_KEY` as a **Secret** in the Secrets tab.

### Run Tests

```bash
pip install pytest
pytest test_agent.py -v
```

## Example Questions

| Question | Expected Match |
| --- | --- |
| "What does EVA do?" | Eligibility Verification (EVA) |
| "What does the claims processing agent do?" | Claims Processing (CAM) |
| "How does PHIL work?" | Payment Posting (PHIL) |
| "Tell me about Thoughtful AI's agents" | General overview |
| "What are the benefits of using Thoughtful AI?" | Platform benefits |
| "What's the weather like?" | Fallback (LLM or static) |

## Tech Stack

| Component | Technology |
| --- | --- |
| Chat UI | [Gradio 6](https://gradio.app/) |
| NLP Matching | [scikit-learn](https://scikit-learn.org/) — TF-IDF + cosine similarity |
| LLM Fallback | [OpenAI](https://platform.openai.com/) (optional, not required) |
| Testing | [pytest](https://docs.pytest.org/) |
| Runtime | Python 3.10+ |
