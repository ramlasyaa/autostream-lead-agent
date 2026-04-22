# 🎬 AutoStream — Social-to-Lead Agentic Workflow

> A production-grade Conversational AI Agent built with **LangGraph + Gemini 1.5 Flash** that handles product queries, detects high-intent users, and captures qualified leads — all from a single multi-turn conversation.

---

## 📁 Project Structure

```
autostream_agent/
├── agent.py            # Core LangGraph agent (intent, RAG, lead capture)
├── main.py             # CLI entrypoint with colored output
├── knowledge_base.json # Local RAG knowledge base (pricing, policies, FAQs)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── README.md
```

---

## 🚀 How to Run Locally

### 1. Clone / navigate to the project

```bash
cd autostream_agent
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

```bash
cp .env.example .env
# Open .env and replace "your_gemini_api_key_here" with your real Gemini API key
# Get one free at: https://aistudio.google.com/app/apikey
```

### 5. Run the agent

```bash
python main.py
```

### 6. Example conversation flow

```
You: Hi there!
Alex: Hey! 👋 Welcome to AutoStream...

You: What's included in the Pro plan?
Alex: The Pro Plan ($79/month) includes...

You: That sounds great, I want to sign up for Pro for my YouTube channel.
Alex: Awesome! 🎉 I'd love to get you set up. What's your name?

You: My name is Priya Sharma
Alex: Great, Priya! What's your email address?

You: priya@gmail.com
Alex: Perfect! Which platform do you primarily create for?

You: YouTube
Alex: 🎉 You're all set, Priya! I've captured your details...

✅ LEAD CAPTURED SUCCESSFULLY
  Name     : Priya Sharma
  Email    : priya@gmail.com
  Platform : Youtube
```

---

## 🏗️ Architecture Explanation (~220 words)

### Why LangGraph?

LangGraph was chosen over a simple ReAct loop or plain AutoGen for three specific reasons:

1. **Explicit state machine control** — The agent's logic is divided into four discrete, testable nodes (`classify_intent → retrieve_context → qualify_lead → generate_response`). Each node reads from and writes to a shared `AgentState` TypedDict, making data flow completely transparent and debuggable.

2. **Deterministic tool gating** — The `qualify_lead` node acts as a gate that prevents `mock_lead_capture()` from firing until all three fields (name, email, platform) are confirmed. With a simple ReAct agent, premature tool calls are hard to prevent; LangGraph's conditional routing (`route_after_retrieve`, `route_after_qualify`) encodes this business logic explicitly in the graph edges.

3. **Persistent, cross-turn state** — LangGraph's `add_messages` reducer automatically appends new messages to the running history without overwriting prior turns. The `AutoStreamAgent` wrapper class re-invokes the compiled graph with the full accumulated state on every turn, giving the LLM a complete 5–6 turn context window.

### RAG Pipeline

Retrieval is performed via keyword-ranked scoring over the local `knowledge_base.json`. The top-4 most relevant chunks (plans, policies, FAQs, company overview) are injected into the LLM system prompt per turn. No vector database is needed at this scale, keeping the setup zero-dependency for storage.

### State Fields

| Field | Purpose |
|---|---|
| `messages` | Full conversation history (LangGraph managed) |
| `intent` | Current turn's classified intent |
| `lead_info` | Dict accumulating `name`, `email`, `platform` |
| `lead_captured` | Flag preventing double tool execution |
| `rag_context` | Retrieved knowledge chunks for current turn |
| `collecting_field` | Tracks which field the agent is currently asking for |

---

## 📱 WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, the following integration architecture would be used:

### Step-by-step

1. **WhatsApp Business API** — Register for Meta's Cloud API (or use a provider like Twilio/360dialog). This gives you a webhook endpoint to receive incoming messages.

2. **Webhook Server** — Stand up a lightweight FastAPI or Flask server that:
   - Receives `POST /webhook` requests from Meta with the raw message payload
   - Parses the sender's phone number, message body, and message ID
   - Verifies the `X-Hub-Signature` header for security

3. **Session Store** — Since WhatsApp conversations are stateless from the server's perspective, persist each `AutoStreamAgent` instance (or its `AgentState` dict) keyed by the sender's phone number in **Redis** (or a simple SQLite table for low traffic). This preserves multi-turn context across messages.

4. **Agent Invocation** — On each incoming message, load the session state, call `agent.chat(user_message)`, save the updated state, and send the reply back via the WhatsApp API `POST /messages` endpoint.

5. **Deployment** — Host the webhook server on **Railway / Render / AWS Lambda** behind HTTPS (required by Meta). Use environment variables for the API key and WhatsApp token.

```
WhatsApp User
     │
     ▼
Meta Cloud API ──► POST /webhook ──► FastAPI Server
                                          │
                                    Load session (Redis)
                                          │
                                    agent.chat(msg)
                                          │
                                    Save session (Redis)
                                          │
                                    POST /messages ──► WhatsApp User
```

### Key Considerations
- **Rate limiting**: Meta enforces per-number message rate limits; implement a queue (Celery + Redis) for high-volume deployments.
- **Template messages**: Initial outbound messages must use pre-approved WhatsApp templates. Only after the user replies can you send free-form text.
- **Media handling**: For voice messages or images, use Whisper / Vision APIs before passing to the agent.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| Agent Framework | LangGraph (LangChain) |
| LLM | Gemini 1.5 Flash |
| RAG | Local JSON + keyword ranking |
| State Management | LangGraph `AgentState` TypedDict |
| CLI | Colorama |

---

## 📊 Evaluation Checklist

- [x] Intent detection (greeting / product_inquiry / high_intent)
- [x] RAG-powered knowledge retrieval from local JSON
- [x] Progressive lead qualification (name → email → platform)
- [x] `mock_lead_capture()` called only after all 3 fields collected
- [x] State persisted across 5–6 conversation turns
- [x] Clean modular code structure
- [x] WhatsApp deployment plan documented

---

*Built for the ServiceHive × Inflx Machine Learning Intern Assignment — April 2026*
