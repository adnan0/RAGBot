import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from tools import AVAILABLE_TOOLS, TOOLS_BY_NAME

load_dotenv()

AGENT_SYSTEM_PROMPT = """You are an intelligent, tool-equipped AI assistant powered by GPT-OSS.
You have access to two specialized tools:

1. `Finance_Calculator`: Use this tool for any arithmetic, financial formulas, percentages, growth calculations, or numeric evaluations. Always pass a valid mathematical expression.
2. `knowledge_search`: Use this tool whenever the user asks about feature engineering, machine learning concepts, or information stored in the local document knowledge base.

Decision Guidelines:
- If a question requires math or financial calculation, call `Finance_Calculator`.
- If a question asks about feature engineering concepts or document details, call `knowledge_search`.
- If a question requires both (e.g., looking up a concept/formula in the document and then calculating a result), call both tools sequentially.
- If a question is a simple greeting or general conversational message that needs neither tool, answer directly.
- Base document answers strictly on the results returned by `knowledge_search`, citing Section and Page numbers when available."""


def initialize_agent_llm(
    model_name: str = "openai/gpt-oss-120b",
    temperature: float = 0.0,
    reasoning_effort: str = "medium",
):
    """Initializes GPT-OSS on Groq and binds both Finance_Calculator and knowledge_search."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

    llm = ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        reasoning_format="parsed",
    )

    # Bind both registered tools from tools.py
    return llm.bind_tools(AVAILABLE_TOOLS)


def run_agent(
    question: str,
    chat_history: list[dict] | None = None,
    max_iterations: int = 5,
) -> dict:
    """
    Executes the full Agentic ReAct loop:
    1. Sends question + history to GPT-OSS with bound tools.
    2. Executes any model-generated tool calls (`Finance_Calculator` / `knowledge_search`).
    3. Feeds ToolMessages back to GPT-OSS until a final answer is produced.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    llm_with_tools = initialize_agent_llm()

    # Build message state
    messages: list[BaseMessage] = [SystemMessage(content=AGENT_SYSTEM_PROMPT)]

    if chat_history:
        for msg in chat_history[-6:]:
            role = msg.get("role")
            content = msg.get("content")
            if role == "user" and content:
                messages.append(HumanMessage(content=content))
            elif role == "assistant" and content:
                messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=question))

    tool_execution_log = []
    final_response: AIMessage | None = None

    # Agent Execution Cycle (Reason -> Act -> Observe)
    for _ in range(max_iterations):
        ai_response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(ai_response)

        # If GPT-OSS did not request any tool, we have our final answer
        if not ai_response.tool_calls:
            final_response = ai_response
            break

        # Otherwise, execute every requested tool call and return observations
        for tool_call in ai_response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            tool_fn = TOOLS_BY_NAME.get(tool_name)
            if tool_fn is None:
                tool_output = f"Error: Tool '{tool_name}' is not registered."
            else:
                tool_output = str(tool_fn.invoke(tool_args))

            tool_execution_log.append(
                {
                    "tool_name": tool_name,
                    "arguments": tool_args,
                    "output": tool_output,
                }
            )

            # Append ToolMessage so GPT-OSS observes the result on the next iteration
            messages.append(
                ToolMessage(
                    content=tool_output,
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            )

    answer_text = (
        final_response.content
        if final_response and final_response.content
        else "Agent reached maximum tool iterations without producing a final response."
    )

    return {
        "question": question,
        "answer": answer_text,
        "tools_used": tool_execution_log,
    }


if __name__ == "__main__":
    test_queries = [
        # Test 1: Mathematical -> should route to Finance_Calculator
        "Calculate the future value of $5,000 invested at 7.5% annual interest for 4 years: 5000 * (1 + 0.075) ** 4",
        # Test 2: Knowledge-based -> should route to knowledge_search
        "What is feature engineering and why is it important?",
        # Test 3: Direct conversational -> should use neither tool
        "Hello! How can you help me today?",
    ]

    for query in test_queries:
        print("\n" + "=" * 75)
        print(f"USER QUESTION: {query}")
        print("=" * 75)

        result = run_agent(query)

        if result["tools_used"]:
            print("\n[Tools Executed]:")
            for idx, step in enumerate(result["tools_used"], start=1):
                print(f"  {idx}. {step['tool_name']} | Args: {step['arguments']}")
        else:
            print("\n[Tools Executed]: None (Answered directly)")

        print(f"\n[Final Answer]:\n{result['answer']}")
