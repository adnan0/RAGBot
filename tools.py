import ast
import math
import operator
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from create_vectorstore import load_local_vectorstore

# ==============================================================================
# 1. SAFE FINANCIAL CALCULATOR TOOL
# ==============================================================================

SAFE_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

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

    cleaned_expr = expression.strip().replace("^", "**")

    try:
        tree = ast.parse(cleaned_expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical syntax: {exc.msg}") from exc

    return _evaluate_ast_node(tree)


@tool(
    "Finance_Calculator",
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
        formatted_result = (
            f"{result:,.6f}".rstrip("0").rstrip(".")
            if isinstance(result, float)
            else f"{result:,}"
        )
        return (
            f"Calculation Successful:\n"
            f"- Expression: {expression}\n"
            f"- Result: {formatted_result}"
        )
    except ZeroDivisionError:
        return f"Calculation Error: Division by zero in expression '{expression}'."
    except Exception as e:
        return f"Calculation Error: Unable to evaluate '{expression}'. Reason: {e}"


# ==============================================================================
# 2. KNOWLEDGE SEARCH TOOL (REUSING EXISTING FAISS VECTOR DATABASE)
# ==============================================================================

_VECTORSTORE_CACHE: FAISS | None = None


def _get_vectorstore() -> FAISS:
    """Loads the saved FAISS index once and reuses it across all tool invocations."""
    global _VECTORSTORE_CACHE
    if _VECTORSTORE_CACHE is None:
        _VECTORSTORE_CACHE = load_local_vectorstore()
    return _VECTORSTORE_CACHE


@tool(
    "knowledge_search",
    description=(
        "Search the local FAISS knowledge base containing feature engineering documentation "
        "to retrieve relevant explanations, techniques, definitions, and examples. "
        "Use this tool whenever the user asks questions about feature engineering or document concepts."
    ),
)
def knowledge_search(query: str) -> str:
    """
    Searches the pre-built FAISS vector store using a natural-language query.

    Args:
        query: A clear natural-language search query describing the information needed.
    """
    if not query or not query.strip():
        return "Knowledge Search Error: Search query cannot be empty."

    try:
        vectorstore = _get_vectorstore()
        # Retrieve top 4 chunks along with L2 distance scores (lower score = closer match)
        results_with_scores = vectorstore.similarity_search_with_score(query.strip(), k=4)

        if not results_with_scores:
            return f"No relevant information found in the knowledge base for query: '{query}'."

        # Filter out completely unrelated matches (for normalized embeddings, L2 distance > 1.65 indicates poor relevance)
        relevant_results = [
            (doc, score) for doc, score in results_with_scores if score <= 1.65
        ]

        if not relevant_results:
            return (
                f"No relevant information found in the knowledge base for query: '{query}'. "
                "The supplied document does not appear to cover this topic."
            )

        formatted_chunks = []
        for idx, (doc, score) in enumerate(relevant_results, start=1):
            meta = doc.metadata
            source = meta.get("source", "Unknown")
            section = meta.get("section", "General")
            start_page = meta.get("start_page", meta.get("page", "?"))
            end_page = meta.get("end_page", start_page)
            page_label = (
                f"Page {start_page}"
                if start_page == end_page
                else f"Pages {start_page}-{end_page}"
            )

            formatted_chunks.append(
                f"[Result {idx} | File: {source} | Section: {section} | {page_label}]\n"
                f"{doc.page_content}"
            )

        return "\n\n---\n\n".join(formatted_chunks)

    except Exception as e:
        return f"Knowledge Search Error: Failed to search vector database. Reason: {e}"


# Export both tools together for the agent
AVAILABLE_TOOLS = [finance_calculator, knowledge_search]
TOOLS_BY_NAME = {t.name: t for t in AVAILABLE_TOOLS}


if __name__ == "__main__":
    print("Registered Tools:", [t.name for t in AVAILABLE_TOOLS])
    print("-" * 60)

    print("\n1. Testing knowledge_search (Valid topic):")
    print(knowledge_search.invoke({"query": "What is feature engineering and why is it important?"})[:400] + "...\n")

    print("2. Testing knowledge_search (Out-of-scope topic):")
    print(knowledge_search.invoke({"query": "Recipe for baking chocolate chip cookies"}))
