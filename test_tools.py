from tools import finance_calculator


def run_tool_tests() -> None:
    """Tests the Finance_Calculator tool independently across valid and invalid inputs."""
    print("=" * 65)
    print(f"Tool Name        : {finance_calculator.name}")
    print(f"Tool Description : {finance_calculator.description}")
    print("=" * 65)

    # 1. Valid mathematical & financial expressions
    valid_expressions = [
        "125 * 48",
        "250 + 750",
        "144 / 12",
        "10000 * (1 + 0.08) ** 5",  # Compound growth example
    ]

    print("\n--- VALID EXPRESSION TESTS ---")
    for expr in valid_expressions:
        output = finance_calculator.invoke({"expression": expr})
        print(f"\nInput Expression : {expr}")
        print(output)

    # 2. Invalid & unsafe input tests
    invalid_expressions = [
        "100 / 0",                         # Division by zero
        "250 + * 50",                      # Syntax error
        "",                                # Empty input
        "__import__('os').system('dir')",  # Blocked code injection attempt
    ]

    print("\n--- INVALID & SAFETY INPUT TESTS ---")
    for expr in invalid_expressions:
        output = finance_calculator.invoke({"expression": expr})
        print(f"\nInput Expression : {repr(expr)}")
        print(output)


if __name__ == "__main__":
    run_tool_tests()
