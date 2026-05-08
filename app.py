"""
Financial Markets Research Agent - Streamlit UI (Dark Theme + ReAct Visualization)

Interactive chat interface for the LangGraph Financial Markets Research Agent.
Shows real-time ReAct reasoning cycles: Thinking -> Action -> Observation -> Answer.

Author: Devjothi Dutta
Course: ISI Applied Agentic AI - Module 10 (AgenticOps)
Date: April 2026
"""

import streamlit as st
import time
from datetime import datetime
import html as html_lib

from agent import create_financial_agent, stream_agent

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Financial Markets Research Agent | ISI Module 10",
    page_icon="\U0001f4c8",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark Theme CSS
# ---------------------------------------------------------------------------
DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ---- Root overrides ---- */
:root {
    --bg-primary: #0f0f1e;
    --bg-secondary: #1a1a2e;
    --bg-surface: #252547;
    --accent-blue: #3282b8;
    --accent-teal: #00adb5;
    --text-primary: #e8e8e8;
    --text-muted: #9a9ab0;
}

/* ---- Global backgrounds ---- */
.stApp, .main, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0f1e 0%, #1a1a2e 100%) !important;
    color: var(--text-primary) !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #252547 100%) !important;
    border-right: 3px solid var(--accent-blue) !important;
}
section[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li {
    color: var(--text-muted) !important;
    font-size: 1.2rem;
}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] h4 {
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1.3rem !important;
}

/* ---- Hide hamburger + footer ---- */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* ---- Chat messages ---- */
[data-testid="stChatMessage"] {
    background: var(--bg-surface) !important;
    border-radius: 10px !important;
    padding: 1rem !important;
    margin-bottom: 0.75rem !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3) !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
    color: var(--text-primary) !important;
    font-size: 1.2rem !important;
}

/* User message border */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    border-left: 4px solid #3282b8 !important;
}
/* Assistant message border */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    border-left: 4px solid #00adb5 !important;
}

/* ---- Chat input ---- */
[data-testid="stChatInput"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--accent-blue) !important;
    border-radius: 12px !important;
}
[data-testid="stChatInput"] textarea {
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1.2rem !important;
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] > div {
    background: #1a1a2e !important;
}

/* ---- Buttons ---- */
.stButton > button {
    background: linear-gradient(135deg, var(--accent-blue), #2471a3) !important;
    color: white !important;
    border: none !important;
    border-radius: 20px !important;
    padding: 0.5rem 1.2rem !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 1.15rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    box-shadow: 0 4px 12px rgba(50,130,184,0.4) !important;
    transform: translateY(-1px) !important;
}

/* ---- Expander ---- */
[data-testid="stExpander"] {
    background: var(--bg-surface) !important;
    border: 1px solid #353564 !important;
    border-radius: 8px !important;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] p,
[data-testid="stExpander"] span {
    color: var(--text-primary) !important;
}

/* ---- Metrics ---- */
[data-testid="stMetric"] {
    background: var(--bg-surface) !important;
    border-radius: 8px !important;
    padding: 0.75rem !important;
}
[data-testid="stMetric"] label, [data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
}

/* ---- Divider ---- */
hr {
    border-color: #353564 !important;
}

/* ---- Code blocks ---- */
code, pre {
    font-family: 'JetBrains Mono', monospace !important;
    background: #181830 !important;
    color: var(--accent-teal) !important;
}

/* ---- Scrollbar ---- */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--accent-blue); border-radius: 4px; }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = None
if "langfuse_handler" not in st.session_state:
    st.session_state.langfuse_handler = None
if "agent_ready" not in st.session_state:
    st.session_state.agent_ready = False
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0
if "total_cycles" not in st.session_state:
    st.session_state.total_cycles = 0
if "session_start" not in st.session_state:
    st.session_state.session_start = datetime.now()
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# ---------------------------------------------------------------------------
# Helper: HTML card builders
# ---------------------------------------------------------------------------
STEP_STYLES = {
    "thinking": {
        "bg": "#1a2744",
        "border": "#3282b8",
        "label_color": "#5ba3d9",
        "icon": "\U0001f9e0",
        "label": "THINKING",
    },
    "tool_call": {
        "bg": "#2d2a1a",
        "border": "#e67e22",
        "label_color": "#f0a04b",
        "icon": "\U0001f527",
        "label": "ACTION",
    },
    "tool_result": {
        "bg": "#1a2d2a",
        "border": "#00adb5",
        "label_color": "#4dd9b4",
        "icon": "\U0001f441",
        "label": "OBSERVATION",
    },
}


def _format_tool_result(content: str) -> str:
    """Format tool result with structured rendering instead of raw text dump."""
    lines = [line for line in content.split("\n") if line.strip()]
    if not lines:
        return '<div style="font-size:1.15rem; color:#9a9ab0; font-style:italic;">No output</div>'

    html_parts = []
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        # Title line (first non-empty line, usually ends with : or is capitalized)
        if i == 0:
            html_parts.append(
                f'<div style="font-weight:600; font-size:1.25rem; color:#e8e8e8; margin-bottom:8px;">'
                f"{html_lib.escape(line)}</div>"
            )
            i += 1
            continue

        # Separator lines (━, ─, ═)
        if any(char in line for char in ["━", "─", "═", "==", "--"]):
            html_parts.append(
                '<hr style="border:none; border-top:1px solid #4dd9b4; margin:6px 0;">'
            )
            i += 1
            continue

        # Numbered list lines (news results)
        if len(line) > 2 and line[0].isdigit() and line[1] in [".", ")"]:
            html_parts.append(
                f'<div style="margin:6px 0; padding-left:12px; border-left:2px solid #4dd9b4;">'
                f'<span style="color:#e8e8e8; font-size:1.15rem;">{html_lib.escape(line)}</span></div>'
            )
            i += 1
            continue

        # Key-value pairs (contains : with short key)
        if ":" in line:
            parts = line.split(":", 1)
            key = parts[0].strip()
            # Only treat as key-value if key is short (< 40 chars) and looks like a label
            if len(key) < 40 and not key.endswith("//"):
                value = parts[1].strip() if len(parts) > 1 else ""
                # Check if this is the start of a key-value block
                kv_lines = [(key, value)]
                j = i + 1
                # Collect consecutive key-value lines
                while j < len(lines):
                    next_line = lines[j].strip()
                    if ":" in next_line:
                        next_parts = next_line.split(":", 1)
                        next_key = next_parts[0].strip()
                        if len(next_key) < 40 and not next_key.endswith("//"):
                            next_value = (
                                next_parts[1].strip() if len(next_parts) > 1 else ""
                            )
                            kv_lines.append((next_key, next_value))
                            j += 1
                        else:
                            break
                    else:
                        break

                # Render as grid if we have multiple consecutive key-value pairs
                if len(kv_lines) > 1:
                    grid_html = '<div style="display:grid; grid-template-columns: auto 1fr; gap: 4px 16px; margin:8px 0;">'
                    for k, v in kv_lines:
                        grid_html += (
                            f'<span style="color:#4dd9b4; font-weight:500; font-size:1.15rem;">{html_lib.escape(k)}</span>'
                            f'<span style="color:#e8e8e8; font-size:1.15rem; font-family: JetBrains Mono, monospace;">{html_lib.escape(v)}</span>'
                        )
                    grid_html += "</div>"
                    html_parts.append(grid_html)
                    i = j
                    continue

        # Default: regular line
        html_parts.append(
            f'<div style="margin:4px 0; color:#e8e8e8; font-size:1.15rem;">{html_lib.escape(line)}</div>'
        )
        i += 1

    return "".join(html_parts)


def _react_step_html(step_type: str, content: str, metadata: dict) -> str:
    """Build an HTML card for a single ReAct step."""
    s = STEP_STYLES[step_type]
    safe_content = html_lib.escape(content)

    if step_type == "tool_call":
        tool_name = metadata.get("tool_name", "unknown")
        args = metadata.get("args", {})
        args_str = ", ".join(f"{k}={v!r}" for k, v in args.items()) if args else ""
        inner = (
            f"<code style='font-family: JetBrains Mono, monospace; font-weight:600; "
            f"color: #f0a04b;'>{html_lib.escape(tool_name)}</code>"
            f"({html_lib.escape(args_str)})"
        )
    elif step_type == "tool_result":
        # Use structured formatting instead of raw text dump
        inner = _format_tool_result(content)
    elif step_type == "thinking":
        # Better formatting for thinking - italic with line breaks
        formatted_thinking = safe_content.replace("\n", "<br>")
        inner = (
            f'<div style="font-size:1.15rem; color:#a8c8e8; line-height:1.6; font-style:italic;">'
            f"{formatted_thinking}</div>"
        )
    else:
        inner = f"<em>{safe_content}</em>"

    return (
        f'<div style="background:{s["bg"]}; border-left:4px solid {s["border"]}; '
        f'border-radius:8px; padding:12px 16px; margin:8px 0; font-family:Inter,sans-serif;">'
        f'<span style="font-size:1.15rem; color:{s["label_color"]}; font-weight:600;">'
        f"{s['icon']} {s['label']}</span>"
        f'<div style="margin-top:6px; color:#e8e8e8; font-size:1.15rem;">{inner}</div>'
        f"</div>"
    )


def _error_card_html(message: str) -> str:
    """Build a red-tinted error card."""
    safe = html_lib.escape(message)
    return (
        '<div style="background:#2d1a1a; border-left:4px solid #e74c3c; '
        'border-radius:8px; padding:12px 16px; margin:8px 0; font-family:Inter,sans-serif;">'
        '<span style="font-size:1.15rem; color:#ff6b6b; font-weight:600;">'
        "\u26a0 ERROR</span>"
        f'<div style="margin-top:6px; color:#e8e8e8; font-size:1.15rem;">{safe}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Auto-initialization
# ---------------------------------------------------------------------------
if not st.session_state.agent_ready:
    with st.spinner("Initializing Financial Markets Research Agent..."):
        try:
            agent, langfuse_handler = create_financial_agent()
            st.session_state.agent = agent
            st.session_state.langfuse_handler = langfuse_handler
            st.session_state.agent_ready = True
        except Exception as exc:
            st.error(f"Failed to initialize agent: {exc}")
            st.stop()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
_status_color = "#2ecc71" if st.session_state.agent_ready else "#e67e22"
_status_text = "Agent Ready" if st.session_state.agent_ready else "Initializing..."
HEADER_HTML = f"""
<div style="background: #252547; border: 1px solid #353564;
    border-image: linear-gradient(90deg, #3282b8, #00adb5) 1;
    border-radius: 0; padding: 1.25rem 1.5rem; margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(0,0,0,0.35);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
    <div>
      <h1 style="margin:0; font-family:'Inter',sans-serif; font-size:1.75rem; color:#e8e8e8;">
        \U0001f4c8 Financial Markets Research Agent
      </h1>
      <p style="margin:0.3rem 0 0; font-size:1.2rem; color:#9a9ab0;">
        LangGraph ReAct &bull; OpenAI gpt-4o-mini &bull; Tavily Search &bull; LangFuse Observability
      </p>
    </div>
    <span style="display:inline-flex; align-items:center; gap:6px;
        background:#1a1a2e; padding:6px 14px; border-radius:20px; font-size:1.1rem;
        color:{_status_color}; border:1px solid {_status_color}40;">
      <span style="width:8px;height:8px;border-radius:50%;background:{_status_color};display:inline-block;"></span>
      {_status_text}
    </span>
  </div>
</div>
"""
st.markdown(HEADER_HTML, unsafe_allow_html=True)

# Clear conversation button in main area
_, clear_col = st.columns([10, 1])
with clear_col:
    if st.button("🗑️", key="clear_main", help="Clear conversation"):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.session_state.total_cycles = 0
        st.session_state.session_start = datetime.now()
        st.rerun()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
EXAMPLE_QUERIES = [
    "What is the current price of Reliance Industries?",
    "Compare TCS and Infosys PE ratios",
    "What's the latest news about HDFC Bank?",
    "Analyze Wipro stock - price, news, and momentum",
    "Is the Indian IT sector overvalued right now?",
]

with st.sidebar:
    # About
    st.markdown(
        '<div style="background:#252547; border-radius:10px; padding:1rem; margin-bottom:0.75rem; '
        'box-shadow:0 2px 8px rgba(0,0,0,0.3);">'
        '<h3 style="margin:0 0 0.5rem; color:#e8e8e8; font-family:Inter,sans-serif;">About</h3>'
        '<p style="color:#9a9ab0; font-size:1.2rem; line-height:1.6; margin:0;">'
        "A ReAct agent that researches Indian stock markets (NSE/BSE). "
        "It reasons step-by-step, calling tools as needed, then synthesises a final answer.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Tools
    st.markdown(
        '<div style="background:#252547; border-radius:10px; padding:1rem; margin-bottom:0.75rem; '
        'box-shadow:0 2px 8px rgba(0,0,0,0.3);">'
        '<h3 style="margin:0 0 0.5rem; color:#e8e8e8; font-family:Inter,sans-serif;">Tools</h3>'
        '<div style="color:#9a9ab0; font-size:1.2rem; line-height:1.9;">'
        '\U0001f4ca <strong style="color:#e8e8e8;">Stock Data Fetcher</strong> &mdash; prices, PE, market cap<br>'
        '\U0001f4f0 <strong style="color:#e8e8e8;">Market News Search</strong> &mdash; Tavily financial news<br>'
        '\U0001f9ee <strong style="color:#e8e8e8;">Financial Calculator</strong> &mdash; returns, PE comparisons'
        "</div></div>",
        unsafe_allow_html=True,
    )

    # Example Queries
    st.markdown(
        '<div style="background:#252547; border-radius:10px; padding:1rem; margin-bottom:0.75rem; '
        'box-shadow:0 2px 8px rgba(0,0,0,0.3);">'
        '<h3 style="margin:0 0 0.5rem; color:#e8e8e8; font-family:Inter,sans-serif;">Example Queries</h3>'
        "</div>",
        unsafe_allow_html=True,
    )
    for i, eq in enumerate(EXAMPLE_QUERIES):
        if st.button(eq, key=f"eq_{i}", use_container_width=True):
            st.session_state.pending_query = eq
            st.rerun()

    st.divider()

    # Session Stats
    elapsed = datetime.now() - st.session_state.session_start
    mins = int(elapsed.total_seconds() // 60)
    secs = int(elapsed.total_seconds() % 60)
    st.markdown(
        '<div style="background:#252547; border-radius:10px; padding:1rem; margin-bottom:0.75rem; '
        'box-shadow:0 2px 8px rgba(0,0,0,0.3);">'
        '<h3 style="margin:0 0 0.5rem; color:#e8e8e8; font-family:Inter,sans-serif;">Session Stats</h3>'
        "</div>",
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Queries", st.session_state.total_queries)
    col2.metric("ReAct Cycles", st.session_state.total_cycles)
    col3.metric("Duration", f"{mins}m {secs}s")

    st.divider()

    # Clear Chat
    if st.button("Clear Chat", key="clear_chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.session_state.total_cycles = 0
        st.session_state.session_start = datetime.now()
        st.rerun()


# ---------------------------------------------------------------------------
# Chat History
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            # Re-render saved ReAct steps
            for step in msg.get("steps", []):
                st.markdown(
                    _react_step_html(step["type"], step["content"], step["metadata"]),
                    unsafe_allow_html=True,
                )
            # Final answer — preserve line breaks
            st.markdown(msg["content"].replace("\n", "  \n"))
            # Metadata expander
            if msg.get("meta_summary"):
                with st.expander("Query metadata"):
                    st.markdown(msg["meta_summary"])


# ---------------------------------------------------------------------------
# Chat Input + ReAct Streaming
# ---------------------------------------------------------------------------
if st.session_state.pending_query:
    user_input = st.session_state.pending_query
    st.session_state.pending_query = None
else:
    user_input = st.chat_input(
        "Ask about Indian stocks (e.g., 'Compare Reliance and TCS')"
    )

if user_input:
    # Add user message
    st.session_state.messages.append(
        {"role": "user", "content": user_input, "timestamp": datetime.now().isoformat()}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    # Process with ReAct visualization
    with st.chat_message("assistant"):
        steps_container = st.container()
        recorded_steps = []
        cycle_count = 0
        final_text = ""
        t_start = time.time()

        try:
            for event in stream_agent(
                user_input,
                st.session_state.agent,
                st.session_state.langfuse_handler,
            ):
                etype = event["type"]
                econtent = event["content"]
                emeta = event["metadata"]

                if etype == "final_answer":
                    final_text = econtent
                    # Preserve line breaks: convert \n to markdown line breaks
                    display_text = econtent.replace("\n", "  \n")
                    st.markdown(display_text)
                else:
                    if etype == "tool_call":
                        cycle_count += 1
                    steps_container.markdown(
                        _react_step_html(etype, econtent, emeta),
                        unsafe_allow_html=True,
                    )
                    recorded_steps.append(
                        {"type": etype, "content": econtent, "metadata": emeta}
                    )

        except Exception as exc:
            err_str = str(exc)
            err_lower = err_str.lower()

            # Classify the error and pick a user-friendly message
            if "rate" in err_lower or "429" in err_lower:
                icon, label, color = "\u23f3", "RATE LIMITED", "#f0a04b"
                user_msg = "OpenAI API rate limit reached. Please wait ~60 seconds before trying again."
            elif (
                "401" in err_str
                or "authentication" in err_lower
                or "api_key" in err_lower
            ):
                icon, label, color = "\U0001f512", "AUTH ERROR", "#ff6b6b"
                user_msg = "API key is invalid or expired. Check the OPENAI_API_KEY in your .env file."
            elif "timeout" in err_lower or "timed out" in err_lower:
                icon, label, color = "\u23f1", "TIMEOUT", "#f0a04b"
                user_msg = "The request timed out. The API may be under heavy load — try again shortly."
            elif "connection" in err_lower or "network" in err_lower:
                icon, label, color = "\U0001f310", "CONNECTION ERROR", "#ff6b6b"
                user_msg = (
                    "Could not reach the OpenAI API. Check your internet connection."
                )
            else:
                icon, label, color = "\u26a0", "ERROR", "#ff6b6b"
                user_msg = "Something went wrong while processing your query. Please try again."

            steps_container.markdown(
                f'<div style="background:#2d1a1a; border-left:4px solid {color}; '
                f'border-radius:8px; padding:12px 16px; margin:8px 0; font-family:Inter,sans-serif;">'
                f'<span style="font-size:1.15rem; color:{color}; font-weight:600;">'
                f"{icon} {label}</span>"
                f'<div style="margin-top:6px; color:#e8e8e8; font-size:1.15rem;">{user_msg}</div>'
                f'<details style="margin-top:8px;"><summary style="color:#9a9ab0; font-size:0.95rem; cursor:pointer;">Technical details</summary>'
                f'<pre style="color:#9a9ab0; font-size:0.85rem; margin-top:6px; white-space:pre-wrap; word-break:break-all;">{html_lib.escape(err_str)}</pre>'
                f"</details></div>",
                unsafe_allow_html=True,
            )
            final_text = f"Error: {user_msg}"

        elapsed_s = time.time() - t_start

        # Metadata expander
        meta_summary = (
            f"**ReAct cycles:** {cycle_count}  \n"
            f"**Time elapsed:** {elapsed_s:.1f}s  \n"
            f"**Steps:** {len(recorded_steps)} intermediate"
        )
        with st.expander("Query metadata"):
            st.markdown(meta_summary)

    # Save to history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_text,
            "steps": recorded_steps,
            "meta_summary": meta_summary,
            "timestamp": datetime.now().isoformat(),
        }
    )
    st.session_state.total_queries += 1
    st.session_state.total_cycles += cycle_count
    st.rerun()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<div style="text-align:center; padding:1.5rem 0 1rem; color:#9a9ab0; font-size:1.1rem; '
    'font-family:Inter,sans-serif; border-top:1px solid #353564; margin-top:2rem;">'
    "ISI Applied Agentic AI &mdash; Module 10: AgenticOps &nbsp;&bull;&nbsp; "
    "Streamlit &bull; LangGraph &bull; OpenAI &bull; Tavily &bull; LangFuse"
    "</div>",
    unsafe_allow_html=True,
)
