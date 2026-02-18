"""
Test suite for the Thoughtful AI customer support agent.

Run with:  pytest test_agent.py -v
"""

import pytest

from agent import ThoughtfulAgent


@pytest.fixture
def agent() -> ThoughtfulAgent:
    """Provide a fresh agent instance for each test."""
    return ThoughtfulAgent()


# ── Exact knowledge-base matches ──────────────────────────────────────────


class TestExactMatches:
    """Each predefined question should return its own answer."""

    def test_eva_exact(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("What does the eligibility verification agent (EVA) do?")
        assert "EVA automates" in resp

    def test_cam_exact(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("What does the claims processing agent (CAM) do?")
        assert "CAM streamlines" in resp

    def test_phil_exact(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("How does the payment posting agent (PHIL) work?")
        assert "PHIL automates" in resp

    def test_about_agents_exact(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("Tell me about Thoughtful AI's Agents.")
        assert "suite of AI-powered" in resp

    def test_benefits_exact(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("What are the benefits of using Thoughtful AI's agents?")
        assert "reduce administrative costs" in resp


# ── Paraphrased / fuzzy matches ───────────────────────────────────────────


class TestParaphrasedMatches:
    """Questions phrased differently should still resolve to the right answer."""

    def test_eva_short(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("What does EVA do?")
        assert "eligibility" in resp.lower()

    def test_cam_short(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("What does CAM do?")
        assert "claims" in resp.lower()

    def test_phil_paraphrase(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("How does PHIL handle payments?")
        assert "payment" in resp.lower()

    def test_benefits_paraphrase(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("Why should I use Thoughtful AI?")
        assert "efficiency" in resp.lower() or "costs" in resp.lower() or "agents" in resp.lower()

    def test_about_paraphrase(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("Tell me about your agents")
        assert "thoughtful ai" in resp.lower() or "agents" in resp.lower()


# ── Greetings & farewells ─────────────────────────────────────────────────


class TestGreetings:
    @pytest.mark.parametrize("msg", ["hi", "Hello", "Hey there", "good morning"])
    def test_greeting_response(self, agent: ThoughtfulAgent, msg: str) -> None:
        resp = agent.get_response(msg)
        assert "welcome" in resp.lower() or "hello" in resp.lower()

    def test_greeting_lists_agents(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("hello")
        assert "EVA" in resp and "CAM" in resp and "PHIL" in resp


class TestFarewells:
    @pytest.mark.parametrize("msg", ["bye", "thanks", "thank you", "take care"])
    def test_farewell_response(self, agent: ThoughtfulAgent, msg: str) -> None:
        resp = agent.get_response(msg)
        assert "great day" in resp.lower() or "welcome" in resp.lower()


# ── Compound messages (bug fix validation) ────────────────────────────────


class TestCompoundMessages:
    """Greetings / farewells embedded in longer messages must NOT swallow the
    real question — they should fall through to the matching pipeline."""

    def test_hi_with_question(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("Hi, what does EVA do?")
        assert "eligibility" in resp.lower() or "EVA" in resp

    def test_thanks_with_question(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("Thanks, but can you tell me about CAM?")
        assert "claims" in resp.lower() or "CAM" in resp

    def test_long_greeting_not_matched(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("Hey I was wondering what PHIL does for payment posting")
        assert "hello" not in resp.lower()


# ── Fallback / out-of-scope ───────────────────────────────────────────────


class TestFallback:
    """Questions outside the KB should trigger the fallback — either the LLM
    response or the static message listing supported topics."""

    def test_unrelated_question(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("What is the weather like today?")
        assert "EVA" in resp or "weather" in resp.lower()

    def test_random_gibberish(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("asdfghjkl qwerty zxcv")
        assert len(resp) > 0

    def test_number_only(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("12345")
        assert len(resp) > 0


# ── Edge cases & robustness ───────────────────────────────────────────────


class TestEdgeCases:
    def test_empty_string(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("")
        assert "empty" in resp.lower()

    def test_whitespace_only(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("   \n\t  ")
        assert "empty" in resp.lower()

    def test_none_input(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response(None)  # type: ignore[arg-type]
        assert "empty" in resp.lower()

    def test_very_long_input(self, agent: ThoughtfulAgent) -> None:
        long_msg = "What does EVA do? " * 500
        resp = agent.get_response(long_msg)
        assert len(resp) > 0

    def test_special_characters(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("!@#$%^&*()")
        assert len(resp) > 0

    def test_unicode_input(self, agent: ThoughtfulAgent) -> None:
        resp = agent.get_response("What does EVA do? \u00e9\u00e8\u00ea")
        assert "eligibility" in resp.lower() or len(resp) > 0


# ── Agent construction ────────────────────────────────────────────────────


class TestConstruction:
    def test_custom_knowledge_base(self) -> None:
        kb = [
            {
                "question": "What is Foo?",
                "answer": "Foo is a test agent.",
                "keywords": ["foo"],
            }
        ]
        custom = ThoughtfulAgent(knowledge_base=kb)
        resp = custom.get_response("Tell me about Foo")
        assert "foo" in resp.lower()

    def test_default_construction(self) -> None:
        a = ThoughtfulAgent()
        assert len(a.questions) == 5
