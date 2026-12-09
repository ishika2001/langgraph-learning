
from datetime import datetime
import ast
import operator

from langchain_core.tools import tool


operations = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate_expression(expression):
    """Safely evaluate basic mathematical expressions."""

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            left = evaluate(node.left)
            right = evaluate(node.right)
            return operations[type(node.op)](left, right)

        if isinstance(node, ast.UnaryOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.operand))

        raise ValueError("Unsupported mathematical expression")

    tree = ast.parse(expression, mode="eval")
    return evaluate(tree.body)


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression such as 25 * 8 or 100 / 4."""

    try:
        result = calculate_expression(expression)
        return str(result)
    except Exception as error:
        return f"Calculation error: {error}"


@tool
def get_current_time() -> str:
    """Get the current local system date and time with timezone."""

    return datetime.now().astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )


tools = [calculator, get_current_time]
