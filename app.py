"""
Project 4: AI Customer Support Chatbot
Tools: Python, NLP libraries (spaCy/nltk), OpenAI API
"""

import os
import re
import streamlit as st
from openai import OpenAI
from datetime import datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Support Bot", page_icon="🎧", layout="wide")
st.title("🎧 AI Customer Support Chatbot")
st.caption("Intent-aware chatbot with industry personas and escalation detection.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")
    api_key    = st.text_input("OpenAI API Key", type="password",
                               value=os.getenv("OPENAI_API_KEY", ""))
    model_name = st.selectbox("Model", ["gpt-3.5-turbo", "gpt-4o"])
    temperature = st.slider("Response temperature", 0.0, 1.0, 0.5, 0.1)

    st.divider()
    st.subheader("Industry persona")
    industry = st.selectbox("Industry", [
        "E-commerce",
        "SaaS / Software",
        "Banking & Finance",
        "Healthcare",
        "Telecommunications",
        "Travel & Hospitality",
    ])

    company_name = st.text_input("Company name (optional)", placeholder="AcmeCorp")

    st.divider()
    st.subheader("Bot behaviour")
    show_intent    = st.toggle("Show detected intent",    value=True)
    show_sentiment = st.toggle("Show sentiment analysis", value=True)
    escalate_human = st.toggle("Auto-escalate complex issues", value=True)
    max_turns      = st.slider("Max turns before handoff", 3, 20, 8)

# ── Intent definitions ────────────────────────────────────────────────────────
INTENT_PATTERNS = {
    "order_tracking":    r"\b(track|where|status|shipped|delivery|arrive)\b",
    "return_refund":     r"\b(return|refund|exchange|send back|money back)\b",
    "billing_payment":   r"\b(charge|bill|invoice|payment|price|fee|cost|overcharged)\b",
    "account_access":    r"\b(login|password|account|locked|reset|access|sign in)\b",
    "technical_issue":   r"\b(error|bug|crash|not working|broken|issue|problem|fail)\b",
    "cancellation":      r"\b(cancel|stop|end|terminate|unsubscribe|close account)\b",
    "product_info":      r"\b(tell me about|what is|how does|feature|include|offer)\b",
    "complaint":         r"\b(angry|frustrated|terrible|awful|worst|unacceptable|disappointed)\b",
    "compliment":        r"\b(great|excellent|love|amazing|thank|happy|satisfied|good)\b",
    "escalation":        r"\b(manager|supervisor|human|agent|speak to|talk to someone)\b",
}

SENTIMENT_KEYWORDS = {
    "positive": r"\b(thank|great|good|love|happy|excellent|wonderful|appreciate)\b",
    "negative": r"\b(angry|frustrated|terrible|awful|worst|hate|disappointed|upset)\b",
    "urgent":   r"\b(urgent|asap|immediately|right now|emergency|critical|now)\b",
}

def detect_intent(text: str) -> str:
    text_lower = text.lower()
    for intent, pattern in INTENT_PATTERNS.items():
        if re.search(pattern, text_lower):
            return intent.replace("_", " ").title()
    return "General Inquiry"

def detect_sentiment(text: str) -> tuple[str, str]:
    text_lower = text.lower()
    for sentiment, pattern in SENTIMENT_KEYWORDS.items():
        if re.search(pattern, text_lower):
            colors = {"positive": "🟢", "negative": "🔴", "urgent": "🟡"}
            return sentiment.title(), colors.get(sentiment, "⚪")
    return "Neutral", "⚪"

# ── Industry system prompts ────────────────────────────────────────────────────
INDUSTRY_PROMPTS = {
    "E-commerce": "You assist customers with orders, shipping, returns, refunds, product info, and account issues for an online retail store.",
    "SaaS / Software": "You assist users with software features, subscription billing, technical bugs, account access, and API questions.",
    "Banking & Finance": "You assist customers with account balances, transactions, loan applications, card issues, and fraud alerts. Always remind users of security best practices.",
    "Healthcare": "You assist patients with appointment scheduling, prescription refills, insurance billing, and accessing test results. Never provide medical advice.",
    "Telecommunications": "You assist customers with internet/phone plan issues, billing, outages, device troubleshooting, and plan upgrades.",
    "Travel & Hospitality": "You assist travellers with bookings, cancellations, check-in details, loyalty points, and travel advisories.",
}

def build_system_prompt(industry: str, company: str, turn_count: int) -> str:
    domain = INDUSTRY_PROMPTS.get(industry, "You are a helpful customer support agent.")
    name   = company if company.strip() else industry
    escalate_note = (
        f"\nIMPORTANT: After {max_turns} turns or if the user explicitly requests a human agent, "
        "respond ONLY with: ESCALATE: <brief reason>" if escalate_human else ""
    )
    return f"""You are a professional, empathetic customer support agent for {name} ({industry}).
{domain}

Guidelines:
- Be concise, warm, and solution-focused.
- Always acknowledge the customer's frustration before offering solutions.
- If you don't know something specific, offer to check or escalate.
- Format multi-step solutions as numbered lists.
- End responses with a follow-up question or offer of further help.
- Current turn: {turn_count} of {max_turns}.
{escalate_note}
"""

# ── Session state ─────────────────────────────────────────────────────────────
if "messages"    not in st.session_state: st.session_state.messages    = []
if "turn_count"  not in st.session_state: st.session_state.turn_count  = 0
if "escalated"   not in st.session_state: st.session_state.escalated   = False
if "intent_log"  not in st.session_state: st.session_state.intent_log  = []

# ── Main layout ───────────────────────────────────────────────────────────────
col_chat, col_dash = st.columns([2, 1])

with col_dash:
    st.subheader("Live dashboard")
    turns_left = max_turns - st.session_state.turn_count
    st.metric("Turns used",   st.session_state.turn_count)
    st.metric("Turns left",   max(0, turns_left))

    if st.session_state.intent_log:
        st.caption("Intent history")
        for entry in st.session_state.intent_log[-6:]:
            st.caption(f"• {entry['intent']} {entry['sentiment_icon']}")

    if st.button("Reset conversation"):
        st.session_state.messages   = []
        st.session_state.turn_count = 0
        st.session_state.escalated  = False
        st.session_state.intent_log = []
        st.rerun()

    st.divider()
    st.caption("Quick test messages")
    quick = [
        "My order hasn't arrived yet",
        "I want to cancel my subscription",
        "I was charged twice this month",
        "The app keeps crashing",
        "I need to speak to a manager",
    ]
    for q in quick:
        if st.button(q, use_container_width=True, key=f"q_{q}"):
            st.session_state._inject = q

with col_chat:
    # Chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("intent") and show_intent:
                st.caption(f"Intent: **{msg['intent']}**")
            if msg.get("sentiment") and show_sentiment:
                st.caption(f"Sentiment: {msg['sentiment_icon']} {msg['sentiment']}")

    # Escalation banner
    if st.session_state.escalated:
        st.warning("This conversation has been escalated to a human agent. "
                   "A team member will be with you shortly.")

    # Input
    user_input = st.chat_input("Type your message…",
                               disabled=st.session_state.escalated or not api_key)

    # Inject quick message
    if hasattr(st.session_state, "_inject") and st.session_state._inject:
        user_input = st.session_state._inject
        st.session_state._inject = None

if user_input and api_key and not st.session_state.escalated:
    intent    = detect_intent(user_input)
    sentiment, sentiment_icon = detect_sentiment(user_input)

    st.session_state.messages.append({
        "role": "user", "content": user_input,
        "intent": intent, "sentiment": sentiment,
        "sentiment_icon": sentiment_icon,
    })
    st.session_state.intent_log.append({"intent": intent, "sentiment_icon": sentiment_icon})
    st.session_state.turn_count += 1

    system_prompt = build_system_prompt(
        industry, company_name, st.session_state.turn_count
    )
    openai_messages = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    client   = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        messages=openai_messages,
        temperature=temperature,
        max_tokens=600,
    )
    reply = response.choices[0].message.content

    # Check for escalation signal
    if reply.startswith("ESCALATE:"):
        reason = reply.replace("ESCALATE:", "").strip()
        st.session_state.escalated = True
        reply = (f"I understand this needs immediate attention. I'm connecting you with "
                 f"a human agent right now. Reason: {reason}\n\n"
                 f"Average wait time: 3-5 minutes. Your ticket ID is "
                 f"**#{datetime.now().strftime('%Y%m%d%H%M%S')}**.")

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()

if not api_key:
    st.info("Enter your OpenAI API key in the sidebar to start chatting.")
