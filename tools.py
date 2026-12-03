import ast
import math
import operator
from langchain_core.tools import tool

# Whitelisted binary operators
SAFE_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

# Whitelisted unary operators
SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Whitelisted math functions & constants for financial formulas
SAFE_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}

SAFE_CONSTANTS = {
    "e": math.e,
    "pi": math.pi,
}


def _evaluate_ast_node(node: ast.AST) -> float | int:
    """Recursively evaluates an AST node using only whitelisted math operations."""
    if isinstance(node, ast.Expression):
        return _evaluate_ast_node(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.Name) and node.id in SAFE_CONSTANTS:
        return SAFE_CONSTANTS[node.id]

    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_BINARY_OPS:
        left = _evaluate_ast_node(node.left)
        right = _evaluate_ast_node(node.right)
        # Guard against excessive exponentiation that could freeze CPU
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent is too large.")
        return SAFE_BINARY_OPS[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_UNARY_OPS:
        operand = _evaluate_ast_node(node.operand)
        return SAFE_UNARY_OPS[type(node.op)](operand)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name not in SAFE_FUNCTIONS:
            raise ValueError(f"Function '{func_name}' is not allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")
        args = [_evaluate_ast_node(arg) for arg in node.args]
        return SAFE_FUNCTIONS[func_name](*args)

    raise ValueError(f"Unsupported or unsafe expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> float | int:
    """Parses and safely evaluates a mathematical expression without using eval()."""
    if not expression or not expression.strip():
        raise ValueError("Expression cannot be empty.")

    # Normalize common caret '^' power notation to Python '**'
    cleaned_expr = expression.strip().replace("^", "**")

    try:
        tree = ast.parse(cleaned_expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical syntax: {exc.msg}") from exc

    return _evaluate_ast_node(tree)


@tool(
    "Finance Calculator",
    description=(
        "Perform every financial calculations and cover every scenario of financial "
        "flows and returns results of these calculation with descriptions."
    ),
)
def finance_calculator(expression: str) -> str:
    """
    Evaluates a mathematical or financial expression safely and returns a descriptive result.

    Args:
        expression: A valid mathematical expression (e.g., "10000 * (1 + 0.08 / 12) ** (12 * 5)").
    """
    try:
        result = safe_calculate(expression)
        # Format cleanly (avoid ugly floating-point trailing noise while keeping precision)
        formatted_result = f"{result:,.6f}".rstrip("0").rstrip(".") if isinstance(result, float) else f"{result:,}"
        return (
            f"Calculation Successful:\n"
            f"- Expression: {expression}\n"
            f"- Result: {formatted_result}"
        )
    except ZeroDivisionError:
        return f"Calculation Error: Division by zero in expression '{expression}'."
    except Exception as e:
        return f"Calculation Error: Unable to evaluate '{expression}'. Reason: {e}"


# List of tools exported for the agent
AVAILABLE_TOOLS = [finance_calculator]


if __name__ == "__main__":
    print("Tool Name       :", finance_calculator.name)
    print("Tool Description:", finance_calculator.description)
    print("Tool Args Schema:", finance_calculator.args_schema.model_json_schema())
    print("-" * 60)

    test_expressions = [
        "10000 * (1 + 0.08) ** 5",          
        "(50000 - 12500) / 12500 * 100",   
        "round(250000 * (0.005 * (1 + 0.005)**360) / ((1 + 0.005)**360 - 1), 2)",  
        "100 / 0",                          
        "__import__('os').system('ls')",    
        "2 + * 5",                         
    ]

    for expr in test_expressions:
        print(f"\nInput : {expr}")
        print(finance_calculator.invoke({"expression": expr}))
