import streamlit as st
from agent import initialize_agent_llm, run_agent

# 1. Page Configuration
st.set_page_config(
    page_title="Agentic Assistant",
    page_icon="🤖",
    layout="centered",
)

# 2. Title & Description
st.title("🤖 Agentic Assistant")
st.markdown(
    "Ask math and finance questions, look up **feature engineering** concepts in the local "
    "knowledge base, or ask general questions. Powered by **GPT-OSS** on **Groq** with "
    "`Finance_Calculator` and `knowledge_search`."
)


# 3. Cache the LLM bundle once across Streamlit reruns
@st.cache_resource(show_spinner="Initializing GPT-OSS agent and tools...")
def load_agent_llm():
    return initialize_agent_llm()


def render_tool_trace(tools_used: list[dict]) -> None:
    """Renders executed tool calls and outputs inside an expandable section."""
    if not tools_used:
        return

    with st.expander(f"🛠️ View Tool Execution Trace ({len(tools_used)} call(s))"):
        for idx, step in enumerate(tools_used, start=1):
            tool_name = step.get("tool_name", "unknown")
            status = step.get("status", "unknown")
            call_id = step.get("tool_call_id", "N/A")
            args = step.get("arguments", {})
            output = str(step.get("output", ""))

            st.markdown(
                f"**Step {idx}:** `{tool_name}` | **Status:** `{status}` | **ID:** `{call_id}`"
            )
            st.json(args)
            st.caption(output)
            if idx < len(tools_used):
                st.divider()


def build_conversation_history(messages: list[dict]) -> list[dict[str, str]]:
    """Extracts clean role/content pairs from session state for the agent."""
    return [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages
        if msg.get("role") in {"user", "assistant"} and msg.get("content")
    ]


# Initialize agent LLM once
try:
    agent_llm = load_agent_llm()
except Exception as e:
    st.error(f"Failed to initialize agent: {e}")
    st.stop()

# Sidebar controls
with st.sidebar:
    st.header("Conversation Controls")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# 4. Initialize Message History in Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# 5. Display Previous Messages on Every Rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("tools_used"):
            render_tool_trace(message["tools_used"])

# 6. Accept New User Question & Run Tool-Equipped Agent
if prompt := st.chat_input("Ask a math/finance question, search the knowledge base, or chat..."):
    prior_history = build_conversation_history(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Reasoning and executing tools..."):
            try:
                result = run_agent(
                    prompt,
                    chat_history=prior_history,
                    llm_bundle=agent_llm,
                )
                answer = result["answer"]
                tools_used = result.get("tools_used", [])

                st.markdown(answer)
                render_tool_trace(tools_used)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "tools_used": tools_used,
                    }
                )
            except Exception as e:
                st.error(f"Error running agent: {e}")