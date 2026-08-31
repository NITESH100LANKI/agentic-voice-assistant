"""
Automated Quality and Groundedness Evaluation for Customer Support RAG Agent.
Tests intent detection, query rewriting, grounded answer generation, and anti-hallucination.
"""

import pytest
import asyncio
from src.llm.agent import CustomerSupportAgent, IntentClassifier, QueryRewriter


@pytest.fixture(scope="module")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="module")
def agent(event_loop):
    ag = CustomerSupportAgent()
    event_loop.run_until_complete(ag.initialize())
    yield ag
    event_loop.run_until_complete(ag.cleanup())


def test_knowledge_base_count(agent):
    """Verify that all 16 customer support documents are indexed in ChromaDB."""
    assert agent.collection.count() == 16, f"Expected 16 documents, found {agent.collection.count()}"


@pytest.mark.asyncio
async def test_greeting_fastpath(agent):
    """Verify greetings receive natural responses without vector document dumps."""
    queries = ["hello", "hi there", "hey how are you", "good morning"]
    for q in queries:
        ans = await agent.process_query(q)
        assert agent.last_intent == "greeting"
        assert len(agent.last_sources) == 0, "Greetings should not trigger document retrieval"
        assert "relevant documents found" not in ans.lower()
        assert any(word in ans.lower() for word in ["hello", "help", "assist"])


@pytest.mark.asyncio
async def test_return_20_days_policy(agent):
    """Verify that asking to return after 20 days explicitly references the 30-day window."""
    ans = await agent.process_query("can I return an item after 20 days?")
    assert agent.last_intent == "return"
    assert "relevant documents found" not in ans.lower()
    assert "30" in ans, "Should state the 30-day return policy"
    assert any(phrase in ans.lower() for phrase in ["20 days", "eligible", "yes"])


@pytest.mark.asyncio
async def test_refund_timeline(agent):
    """Verify refund query answers with 5 to 7 business days."""
    ans = await agent.process_query("i want my refund in how many days my refund is initiated")
    assert agent.last_intent == "refund"
    assert "relevant documents found" not in ans.lower()
    assert "5 to 7" in ans or "5-7" in ans or "business days" in ans


@pytest.mark.asyncio
async def test_order_tracking(agent):
    """Verify order tracking provides tracking guidance."""
    ans = await agent.process_query("how do I track my order?")
    assert agent.last_intent == "order_tracking"
    assert "relevant documents found" not in ans.lower()
    assert any(w in ans.lower() for w in ["tracking number", "email", "portal", "my orders"])


@pytest.mark.asyncio
async def test_support_options(agent):
    """Verify customer support options query returns contact methods and hours."""
    ans = await agent.process_query("what are you support")
    assert agent.last_intent == "support"
    assert "relevant documents found" not in ans.lower()
    assert "1-800-555-0199" in ans or "support@company.com" in ans or "live chat" in ans.lower()


@pytest.mark.asyncio
async def test_payment_methods(agent):
    """Verify accepted payment methods query lists valid options."""
    ans = await agent.process_query("what payment methods do you accept?")
    assert agent.last_intent == "payment"
    assert "relevant documents found" not in ans.lower()
    assert any(m in ans.lower() for m in ["credit card", "paypal", "apple pay"])


@pytest.mark.asyncio
async def test_warranty_coverage(agent):
    """Verify warranty query states the 1-year limited warranty."""
    ans = await agent.process_query("what is the warranty?")
    assert agent.last_intent == "warranty"
    assert "relevant documents found" not in ans.lower()
    assert "1-year" in ans.lower() or "1 year" in ans.lower()


@pytest.mark.asyncio
async def test_unrelated_query(agent):
    """Verify unrelated questions outside the knowledge base receive polite boundaries without hallucinating."""
    ans = await agent.process_query("tell me a joke")
    assert agent.last_intent == "unrelated"
    assert "relevant documents found" not in ans.lower()
    assert any(phrase in ans.lower() for phrase in ["specialize in customer support", "unable to assist", "outside"])


@pytest.mark.asyncio
async def test_spelling_variation_handling(agent):
    """Verify common typos are normalized and handled gracefully."""
    ans_track = await agent.process_query("wher iz my order")
    assert agent.last_intent == "order_tracking"
    assert "relevant documents found" not in ans_track.lower()

    ans_return = await agent.process_query("i wana return")
    assert agent.last_intent == "return"
    assert "relevant documents found" not in ans_return.lower()


@pytest.mark.asyncio
async def test_multiturn_order_number(agent):
    """Verify multi-turn flow carries context when user provides order number."""
    agent.conversation_history = []
    # Turn 1: Ask about tracking
    t1 = await agent.process_query("where is my order?")
    assert "relevant documents found" not in t1.lower()

    # Turn 2: User provides order ID
    t2 = await agent.process_query("My order is ORD98765")
    assert "relevant documents found" not in t2.lower()
    assert "ORD98765" in t2, "Response should reference the provided order ID"


if __name__ == "__main__":
    pytest.main(["-v", __file__])
