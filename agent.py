import os
from typing import Any
from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_groq import ChatGroq
from tools import AVAILABLE_TOOLS, TOOLS_BY_NAME

load_dotenv()

AGENT_SYSTEM_PROMPT = """You are an intelligent, tool-equipped AI assistant powered by GPT-OSS.
You have access to two specialized tools:

1. `Finance_Calculator`: Use this tool for any arithmetic, financial formulas, percentages, growth calculations, or numeric evaluations. Always pass a valid mathematical expression.
2. `knowledge_search`: Use this tool whenever the user asks about feature engineering, machine learning concepts, or information stored in the local document knowledge base.

Decision Guidelines:
- If a question requires math or financial calculation, call `Finance_Calculator`.
- If a question asks about feature engineering concepts or document details, call `knowledge_search`.
- If a question requires both (e.g., looking up a concept/formula in the document and then calculating a result), call both tools sequentially or as needed.
- If a question is a simple greeting, capability question, or general conversational message that needs neither tool, answer directly.
- Once tool results are returned, always synthesize a clear, accurate final answer for the user.
- Base document answers strictly on the results returned by `knowledge_search`, citing Section and Page numbers when available."""


def _extract_text(content: str | list[Any]) -> str:
    """Normalizes string or content-block list responses into clean text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part.strip() for part in parts if part and part.strip())
    return ""


def initialize_agent_llm(
    model_name: str = "openai/gpt-oss-120b",
    temperature: float = 0.0,
    reasoning_effort: str = "medium",
) -> tuple[ChatGroq, Any]:
    """
    Initializes GPT-OSS on Groq and returns both:
    - base_llm: plain model for forced final synthesis if max_iterations is hit
    - llm_with_tools: tool-bound model for the ReAct execution loop
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

    base_llm = ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        reasoning_format="parsed",
    )
    llm_with_tools = base_llm.bind_tools(AVAILABLE_TOOLS)
    return base_llm, llm_with_tools


def execute_tool_call(tool_call: dict[str, Any]) -> tuple[ToolMessage, dict[str, Any]]:
    """
    Executes a single tool call from an AIMessage, associates its output with
    `tool_call_id` in a `ToolMessage`, and returns both the message and an audit log entry.
    """
    tool_call_id: str = tool_call["id"]
    tool_name: str = tool_call["name"]
    tool_args: dict[str, Any] = tool_call.get("args", {}) or {}

    tool_fn = TOOLS_BY_NAME.get(tool_name)
    status = "success"

    if tool_fn is None:
        status = "error"
        tool_output = f"Error: Tool '{tool_name}' is not registered in TOOLS_BY_NAME."
    else:
        try:
            raw_result = tool_fn.invoke(tool_args)
            tool_output = str(raw_result)
        except Exception as exc:
            status = "error"
            tool_output = f"Error executing '{tool_name}' with args {tool_args}: {exc}"

    tool_message = ToolMessage(
        content=tool_output,
        tool_call_id=tool_call_id,
        name=tool_name,
    )

    log_entry = {
        "tool_call_id": tool_call_id,
        "tool_name": tool_name,
        "arguments": tool_args,
        "status": status,
        "output": tool_output,
    }
    return tool_message, log_entry


def run_agent(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    max_iterations: int = 5,
    llm_bundle: tuple[ChatGroq, Any] | None = None,
) -> dict[str, Any]:
    """
    Executes the full tool-calling loop:
    1. Receive user question & build SystemMessage + history + HumanMessage.
    2. Send messages to GPT-OSS with bound tools.
    3. Inspect response for tool_calls; if none, return final answer.
    4. Identify tool name, extract arguments, execute tool, collect output.
    5. Associate each result via `tool_call_id` in a `ToolMessage`.
    6. Append `AIMessage` and `ToolMessage`s back to `messages` and repeat until final answer.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    base_llm, llm_with_tools = llm_bundle if llm_bundle is not None else initialize_agent_llm()

    messages: list[BaseMessage] = [SystemMessage(content=AGENT_SYSTEM_PROMPT)]

    if chat_history:
        for msg in chat_history[-6:]:
            role = msg.get("role")
            content = msg.get("content")
            if role == "user" and content:
                messages.append(HumanMessage(content=content))
            elif role == "assistant" and content:
                messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=question.strip()))

    tool_execution_log: list[dict[str, Any]] = []
    final_response: AIMessage | None = None

    for _ in range(max_iterations):
        ai_response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(ai_response)

        # Case 1: No tool calls requested -> model produced direct/final response
        if not ai_response.tool_calls:
            final_response = ai_response
            break

        # Case 2: One or more tool calls requested -> execute every one and link by tool_call_id
        for tool_call in ai_response.tool_calls:
            tool_msg, log_entry = execute_tool_call(tool_call)
            tool_execution_log.append(log_entry)
            messages.append(tool_msg)

    # Ensure a final text response is generated even if max_iterations is reached
    if final_response is not None:
        answer_text = _extract_text(final_response.content)
    else:
        messages.append(
            HumanMessage(
                content=(
                    "You have reached the tool step limit. Provide a clear, complete final answer "
                    "using only the tool results already returned."
                )
            )
        )
        synthesis_msg: AIMessage = base_llm.invoke(messages)
        answer_text = _extract_text(synthesis_msg.content) or (
            "Unable to generate a final response after tool execution."
        )

    return {
        "question": question,
        "answer": answer_text,
        "tools_used": tool_execution_log,
        "messages": messages,
    }


def run_agent_verification_tests() -> None:
    """Runs verification tests across Calculator, Knowledge Search, and General queries."""
    verification_tests = [
        ("Calculator Routing", "What is 125 * 48?"),
        ("Knowledge Search Routing", "What is feature engineering?"),
        ("General Conversation", "What can you help me with?"),
    ]

    shared_llm = initialize_agent_llm()

    for label, query in verification_tests:
        print("\n" + "=" * 75)
        print(f"{label} | QUERY: {query}")
        print("=" * 75)

        result = run_agent(query, llm_bundle=shared_llm)

        if result["tools_used"]:
            print("\n[Tools Executed]:")
            for idx, step in enumerate(result["tools_used"], start=1):
                print(
                    f"  {idx}. {step['tool_name']} "
                    f"(call_id={step['tool_call_id']}, status={step['status']}) "
                    f"| Args: {step['arguments']}"
                )
                print(f"     Output: {step['output']}")
        else:
            print("\n[Tools Executed]: None (Direct response)")

        print(f"\n[Final Answer]:\n{result['answer']}")


if __name__ == "__main__":
    run_agent_verification_tests()