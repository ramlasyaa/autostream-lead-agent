"""
AutoStream Conversational AI Agent
===================================
Architecture:
  - Framework  : LangGraph (state machine over conversation turns)
  - LLM        : Gemini 1.5 Flash via langchain-google-genai
  - RAG        : Local JSON knowledge base with keyword-ranked retrieval
  - Tools      : mock_lead_capture() triggered only after full lead qualification
  - State      : TypedDict persisted across every graph node
"""

from __future__ import annotations

import json
import os
import re
from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

load_dotenv()

# ─────────────────────────────────────────────
# 1.  KNOWLEDGE BASE  (RAG layer)
# ─────────────────────────────────────────────

KB_PATH = Path(__file__).parent / "knowledge_base.json"

def _load_kb() -> dict:
    with open(KB_PATH, "r") as f:
        return json.load(f)

KNOWLEDGE_BASE = _load_kb()


def retrieve_knowledge(query: str) -> str:
    """
    Simple keyword-ranked retrieval over the local JSON knowledge base.
    Returns a focused context string that is injected into the LLM prompt.
    """
    query_lower = query.lower()
    chunks: list[tuple[int, str]] = []  # (score, text)

    # ── company overview ──
    company = KNOWLEDGE_BASE["company"]
    company_text = (
        f"Company: {company['name']}\n"
        f"Tagline: {company['tagline']}\n"
        f"About: {company['description']}"
    )
    score = sum(1 for kw in ["autostream", "company", "about", "what is"] if kw in query_lower)
    chunks.append((score, company_text))

    # ── pricing plans ──
    for plan in KNOWLEDGE_BASE["plans"]:
        plan_text = (
            f"{plan['name']}: ${plan['price_monthly']}/month (${plan['price_yearly']}/year)\n"
            f"Features: {', '.join(plan['features'])}\n"
            f"Best for: {plan['best_for']}"
        )
        score = sum(
            1
            for kw in [
                "price", "pricing", "cost", "plan", "basic", "pro",
                "feature", "resolution", "video", "storage", "caption",
                "unlimited", "4k", "720p", "cheap", "expensive",
            ]
            if kw in query_lower
        )
        if plan["name"].lower().split()[0] in query_lower:
            score += 3
        chunks.append((score, plan_text))

    # ── policies ──
    for policy in KNOWLEDGE_BASE["policies"]:
        policy_text = f"{policy['topic']}: {policy['detail']}"
        score = sum(
            1
            for kw in [
                "refund", "cancel", "support", "trial", "free", "upgrade",
                "downgrade", "policy", "guarantee", "24/7",
            ]
            if kw in query_lower
        )
        if policy["topic"].lower().split()[0] in query_lower:
            score += 2
        chunks.append((score, policy_text))

    # ── FAQs ──
    for faq in KNOWLEDGE_BASE["faqs"]:
        faq_text = f"Q: {faq['question']}\nA: {faq['answer']}"
        score = sum(
            1
            for kw in ["youtube", "instagram", "tiktok", "format", "reels", "free", "cancel"]
            if kw in query_lower
        )
        if any(kw in faq["question"].lower() for kw in query_lower.split()):
            score += 2
        chunks.append((score, faq_text))

    # Sort by relevance; grab top 4 chunks (always include at least top 2)
    chunks.sort(key=lambda x: -x[0])
    top = chunks[:4] if chunks[0][0] > 0 else chunks[:2]
    return "\n\n---\n\n".join(text for _, text in top)


# ─────────────────────────────────────────────
# 2.  TOOL  –  mock_lead_capture
# ─────────────────────────────────────────────

def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Simulates persisting a qualified lead to a CRM system.
    In production this would POST to a real API endpoint.
    """
    print(
        f"\n{'='*55}\n"
        f"  ✅  LEAD CAPTURED SUCCESSFULLY\n"
        f"{'='*55}\n"
        f"  Name     : {name}\n"
        f"  Email    : {email}\n"
        f"  Platform : {platform}\n"
        f"{'='*55}\n"
    )
    return f"Lead captured successfully: {name}, {email}, {platform}"


# ─────────────────────────────────────────────
# 3.  STATE DEFINITION
# ─────────────────────────────────────────────

class Intent(str, Enum):
    GREETING = "greeting"
    PRODUCT_INQUIRY = "product_inquiry"
    HIGH_INTENT = "high_intent"
    UNKNOWN = "unknown"


class LeadInfo(TypedDict, total=False):
    name: Optional[str]
    email: Optional[str]
    platform: Optional[str]


class AgentState(TypedDict):
    # LangGraph managed message list (append-only via add_messages reducer)
    messages: Annotated[list, add_messages]
    # Detected intent for the current turn
    intent: str
    # Accumulated lead details across multiple turns
    lead_info: LeadInfo
    # Whether lead capture tool has already fired
    lead_captured: bool
    # RAG context retrieved for the current turn
    rag_context: str
    # Which field the agent is currently collecting ("name"|"email"|"platform"|"")
    collecting_field: str


# ─────────────────────────────────────────────
# 4.  LLM INITIALISATION
# ─────────────────────────────────────────────

_llm_instance: Optional[ChatGroq] = None


def _get_llm() -> ChatGroq:
    """Lazy singleton — API key is only required when the agent is first used."""
    global _llm_instance
    if _llm_instance is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not found. "
                "Set it in a .env file or as an environment variable."
            )
        _llm_instance = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=api_key,
            temperature=0.3,
        )
    return _llm_instance

# ─────────────────────────────────────────────
# 5.  GRAPH NODES
# ─────────────────────────────────────────────

# ── 5.1  Intent Classifier ──────────────────

INTENT_SYSTEM = """You are an intent classifier for AutoStream, a SaaS video editing platform.
Classify the user's latest message into EXACTLY ONE of:
  - greeting       : casual hello, thanks, generic chit-chat
  - product_inquiry: asking about features, pricing, plans, policies, trial, support
  - high_intent    : ready to sign up, buy, start trial, or explicitly expresses desire to use the product

Respond with ONLY the label (one of: greeting, product_inquiry, high_intent). No explanation."""


def classify_intent(state: AgentState) -> AgentState:
    """Node: classify the latest user message into an Intent bucket."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
    )
    if last_human is None:
        return {**state, "intent": Intent.UNKNOWN}

    response = _get_llm().invoke(
        [
            SystemMessage(content=INTENT_SYSTEM),
            HumanMessage(content=last_human.content),
        ]
    )
    raw = response.content.strip().lower()
    if "high_intent" in raw:
        detected = Intent.HIGH_INTENT
    elif "product_inquiry" in raw:
        detected = Intent.PRODUCT_INQUIRY
    elif "greeting" in raw:
        detected = Intent.GREETING
    else:
        detected = Intent.UNKNOWN

    return {**state, "intent": detected}


# ── 5.2  RAG Retriever ──────────────────────

def retrieve_context(state: AgentState) -> AgentState:
    """Node: fetch relevant knowledge-base snippets for product/intent messages."""
    if state["intent"] in (Intent.PRODUCT_INQUIRY, Intent.HIGH_INTENT, Intent.UNKNOWN):
        last_human = next(
            (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
        )
        query = last_human.content if last_human else ""
        context = retrieve_knowledge(query)
    else:
        context = ""
    return {**state, "rag_context": context}


# ── 5.3  Lead Qualification ─────────────────

def _extract_field(text: str, field: str) -> Optional[str]:
    """
    Heuristically pull out name / email / platform from free-form user text.
    Falls back to None so the agent will re-ask.
    """
    if field == "email":
        match = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
        return match.group(0) if match else None

    if field == "platform":
        platforms = [
            "youtube", "instagram", "tiktok", "twitter", "facebook",
            "linkedin", "twitch", "snapchat", "pinterest",
        ]
        for p in platforms:
            if p in text.lower():
                return p.capitalize()
        # Accept any single capitalised word/phrase as a platform name
        words = text.strip().split()
        if 1 <= len(words) <= 3:
            return " ".join(w.capitalize() for w in words)
        return None

    if field == "name":
        # Strip filler words and treat the remaining text as the name
        cleaned = re.sub(
            r"\b(my name is|i am|i'm|call me|it's|its)\b", "", text, flags=re.IGNORECASE
        ).strip(" .,!?")
        cleaned = re.sub(r"\s+", " ", cleaned)
        if cleaned and len(cleaned.split()) <= 5:
            return cleaned.title()
        return None

    return None


def qualify_lead(state: AgentState) -> AgentState:
    """
    Node: only active when intent == HIGH_INTENT or we're mid-collection.
    Progressively collects name → email → platform then fires the tool.
    """
    lead_info: LeadInfo = dict(state.get("lead_info") or {})
    lead_captured: bool = state.get("lead_captured", False)
    collecting_field: str = state.get("collecting_field", "")

    if lead_captured:
        return state  # nothing to do

    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
    )
    user_text = last_human.content if last_human else ""

    # If we're in the middle of collecting a specific field, try to parse it
    if collecting_field:
        extracted = _extract_field(user_text, collecting_field)
        if extracted:
            lead_info[collecting_field] = extracted  # type: ignore[literal-required]
            collecting_field = ""  # reset; next missing field will be determined below

    # Determine next missing field
    next_field = ""
    if not lead_info.get("name"):
        next_field = "name"
    elif not lead_info.get("email"):
        next_field = "email"
    elif not lead_info.get("platform"):
        next_field = "platform"

    # If all three collected → fire the tool
    if not next_field:
        result = mock_lead_capture(
            name=lead_info["name"],        # type: ignore[arg-type]
            email=lead_info["email"],      # type: ignore[arg-type]
            platform=lead_info["platform"],# type: ignore[arg-type]
        )
        return {
            **state,
            "lead_info": lead_info,
            "lead_captured": True,
            "collecting_field": "",
            "messages": state["messages"] + [
                AIMessage(content=(
                    f"🎉 You're all set, **{lead_info['name']}**! "
                    f"I've captured your details and our team will reach out to **{lead_info['email']}** "
                    f"shortly to get your AutoStream Pro trial activated for your **{lead_info['platform']}** content.\n\n"
                    f"In the meantime, feel free to explore our 14-day free trial at **autostream.io** "
                    f"— no credit card required. Is there anything else I can help you with? 😊"
                ))
            ],
        }

    return {
        **state,
        "lead_info": lead_info,
        "lead_captured": False,
        "collecting_field": next_field,
    }


# ── 5.4  Response Generator ─────────────────

SYSTEM_PROMPT = """You are Alex, a friendly and knowledgeable sales assistant for AutoStream — an AI-powered, automated video editing SaaS for content creators.

Your personality:
- Warm, helpful, and enthusiastic about helping creators grow
- Professional but conversational; never robotic or scripted
- Concise — avoid walls of text; use bullet points where helpful

Your knowledge source (RAG context) is provided below. Use it accurately and NEVER hallucinate numbers or features.

Rules:
1. If intent is 'greeting', respond warmly and invite the user to ask about AutoStream.
2. If intent is 'product_inquiry', answer precisely using the RAG context.
3. If intent is 'high_intent' and you are collecting lead information:
   - Ask for EXACTLY ONE piece of information at a time (name → email → platform).
   - Do NOT ask for information already collected; it is noted in the system context.
   - Be warm and encouraging.
4. Never fabricate prices, features, or policies outside the RAG context.
5. Keep responses under 200 words unless a detailed comparison is requested.
"""


def generate_response(state: AgentState) -> AgentState:
    """Node: generate the final assistant reply using LLM + RAG context."""

    # Skip if qualify_lead already appended a completion message
    if state.get("lead_captured"):
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage):
            return state

    intent = state.get("intent", Intent.UNKNOWN)
    rag_context = state.get("rag_context", "")
    lead_info = state.get("lead_info") or {}
    collecting_field = state.get("collecting_field", "")

    # Build dynamic system context chunk
    lead_status_lines = []
    if lead_info.get("name"):
        lead_status_lines.append(f"  • Name already collected: {lead_info['name']}")
    if lead_info.get("email"):
        lead_status_lines.append(f"  • Email already collected: {lead_info['email']}")
    if lead_info.get("platform"):
        lead_status_lines.append(f"  • Platform already collected: {lead_info['platform']}")
    if collecting_field:
        lead_status_lines.append(f"  • Currently asking for: {collecting_field}")

    dynamic_context = ""
    if rag_context:
        dynamic_context += f"\n\n[KNOWLEDGE BASE CONTEXT]\n{rag_context}"
    if lead_status_lines:
        dynamic_context += "\n\n[LEAD COLLECTION STATUS]\n" + "\n".join(lead_status_lines)
    dynamic_context += f"\n\n[DETECTED INTENT]: {intent}"

    full_system = SYSTEM_PROMPT + dynamic_context

    # Construct messages for the LLM (system + full history)
    lc_messages = [SystemMessage(content=full_system)] + state["messages"]
    response = _get_llm().invoke(lc_messages)

    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=response.content)],
    }


# ─────────────────────────────────────────────
# 6.  ROUTING LOGIC
# ─────────────────────────────────────────────

def route_after_intent(state: AgentState) -> str:
    """After classify_intent, decide whether we need RAG retrieval."""
    # ALWAYS go through qualify_lead if we're mid-collection, regardless of intent
    if state.get("collecting_field"):
        return "retrieve_context"
    intent = state.get("intent", Intent.UNKNOWN)
    if intent in (Intent.PRODUCT_INQUIRY, Intent.HIGH_INTENT, Intent.UNKNOWN):
        return "retrieve_context"
    return "generate_response"  # greeting → skip RAG


def route_after_retrieve(state: AgentState) -> str:
    """After retrieve_context, check if we need lead qualification."""
    intent = state.get("intent", Intent.UNKNOWN)
    lead_captured = state.get("lead_captured", False)

    if intent == Intent.HIGH_INTENT and not lead_captured:
        return "qualify_lead"
    # Also continue qualification if we're mid-collection
    if state.get("collecting_field"):
        return "qualify_lead"
    return "generate_response"


def route_after_qualify(state: AgentState) -> str:
    """After qualify_lead, decide if we still need a generated response."""
    if state.get("lead_captured"):
        # qualify_lead already appended the confirmation message
        last_msg = state["messages"][-1] if state["messages"] else None
        if isinstance(last_msg, AIMessage):
            return END  # type: ignore[return-value]
    return "generate_response"


# ─────────────────────────────────────────────
# 7.  BUILD THE LANGGRAPH
# ─────────────────────────────────────────────

def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("retrieve_context", retrieve_context)
    workflow.add_node("qualify_lead", qualify_lead)
    workflow.add_node("generate_response", generate_response)

    # Set entry point
    workflow.set_entry_point("classify_intent")

    # Conditional edges
    workflow.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "retrieve_context": "retrieve_context",
            "generate_response": "generate_response",
        },
    )
    workflow.add_conditional_edges(
        "retrieve_context",
        route_after_retrieve,
        {
            "qualify_lead": "qualify_lead",
            "generate_response": "generate_response",
        },
    )
    workflow.add_conditional_edges(
        "qualify_lead",
        route_after_qualify,
        {
            "generate_response": "generate_response",
            END: END,
        },
    )
    workflow.add_edge("generate_response", END)

    return workflow.compile()


GRAPH = build_graph()


# ─────────────────────────────────────────────
# 8.  CONVERSATION RUNNER (stateful wrapper)
# ─────────────────────────────────────────────

class AutoStreamAgent:
    """
    Stateful wrapper around the LangGraph that persists conversation state
    across multiple turns (5–6+ turns as required).
    """

    def __init__(self):
        self._state: AgentState = {
            "messages": [],
            "intent": Intent.UNKNOWN,
            "lead_info": {},
            "lead_captured": False,
            "rag_context": "",
            "collecting_field": "",
        }

    def chat(self, user_input: str) -> str:
        """
        Process one user turn and return the agent's response string.
        State is automatically persisted for the next turn.
        """
        # Append user message to existing state
        self._state = {
            **self._state,
            "messages": self._state["messages"] + [HumanMessage(content=user_input)],
        }

        # Run the graph
        result = GRAPH.invoke(self._state)
        self._state = result  # type: ignore[assignment]

        # Extract the latest AI message
        last_ai = next(
            (m for m in reversed(self._state["messages"]) if isinstance(m, AIMessage)),
            None,
        )
        return last_ai.content if last_ai else "I'm sorry, something went wrong. Please try again."

    @property
    def current_intent(self) -> str:
        return self._state.get("intent", Intent.UNKNOWN)

    @property
    def lead_captured(self) -> bool:
        return self._state.get("lead_captured", False)

    @property
    def lead_info(self) -> LeadInfo:
        return self._state.get("lead_info", {})
