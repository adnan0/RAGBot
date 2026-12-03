from agent import initialize_agent_llm, run_agent


def display_agent_result(result: dict) -> None:
    """Displays the tools executed by the agent, their inputs/outputs, and the final answer."""
    print("\n" + "=" * 75)
    print(f"USER QUESTION : {result['question']}")
    print("=" * 75)

    # 1. Inspect tool execution trace
    tools_used = result.get("tools_used", [])
    print("\n--- AGENT TOOL EXECUTION TRACE ---")
    if tools_used:
        print(f"Total Tool Calls Executed: {len(tools_used)}\n")
        for idx, step in enumerate(tools_used, start=1):
            call_id = step.get("tool_call_id", "N/A")
            status = step.get("status", "unknown")
            print(f"  Step #{idx} | Tool    : {step['tool_name']} (status={status}, id={call_id})")
            print(f"           | Args    : {step['arguments']}")
            preview = str(step["output"])[:220].replace("\n", " ")
            suffix = "..." if len(str(step["output"])) > 220 else ""
            print(f"           | Output  : {preview}{suffix}\n")
    else:
        print("None (GPT-OSS answered directly without invoking any tool).\n")

    # 2. Display the final synthesized answer
    print("--- FINAL AGENT ANSWER ---")
    print(result["answer"])
    print("=" * 75)


def run_cli() -> None:
    """Interactive terminal runner to test Finance_Calculator and knowledge_search routing."""
    print("=" * 75)
    print("AGENT ROUTING & EXECUTION TEST (Finance_Calculator + knowledge_search)")
    print("=" * 75)
    print("Suggested test cases:")
    print("  1. What is 125 * 48? (Routes to Finance_Calculator)")
    print("  2. What are the main types of feature engineering? (Routes to knowledge_search)")
    print("  3. If I invest $10,000 at 8% annual interest compounded annually for 5 years, what is the total? (Finance_Calculator)")
    print("  4. Hello! Who are you? (Direct answer - no tool)")
    print("\nType '1'-'4' for sample prompts, ask your own question, 'clear' to reset memory, or 'exit'.\n")

    sample_prompts = {
        "1": "What is 125 * 48?",
        "2": "What are the main types of feature engineering?",
        "3": "If I invest $10,000 at 8% annual interest compounded annually for 5 years, what is the total?",
        "4": "Hello! Who are you?",
    }

    shared_llm = initialize_agent_llm()
    chat_history: list[dict[str, str]] = []

    while True:
        try:
            user_input = input("Enter your question: ").strip()
        except KeyboardInterrupt:
            print("\nExiting agent test.")
            break

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Exiting agent test.")
            break

        if user_input.lower() == "clear":
            chat_history.clear()
            print("Conversation history cleared.\n")
            continue

        if not user_input:
            print("Please enter a valid question.\n")
            continue

        question = sample_prompts.get(user_input, user_input)

        print("\nRunning agent...")
        result = run_agent(
            question,
            chat_history=chat_history,
            llm_bundle=shared_llm,
        )
        display_agent_result(result)

        # Save turn to chat_history so you can test multi-turn follow-up questions
        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": result["answer"]})


if __name__ == "__main__":
    run_cli()