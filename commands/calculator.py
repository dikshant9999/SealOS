"""A restricted arithmetic evaluator that never executes Python code."""

import ast
import math
import operator


MAX_EXPRESSION_LENGTH = 200
MAX_AST_NODES = 50
MAX_AST_DEPTH = 20
MAX_INTEGER_BITS = 4_096
MAX_EXPONENT = 100
_BINARY_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _validate_tree(tree: ast.AST) -> None:
    count = 0

    def visit(node: ast.AST, depth: int = 0) -> None:
        nonlocal count
        count += 1
        if count > MAX_AST_NODES or depth > MAX_AST_DEPTH:
            raise ValueError("expression is too complex")
        for child in ast.iter_child_nodes(node):
            visit(child, depth + 1)

    visit(tree)


def _validate_number(value: int | float) -> int | float:
    if isinstance(value, bool):
        raise ValueError("boolean values are not arithmetic")
    if isinstance(value, int) and value.bit_length() > MAX_INTEGER_BITS:
        raise ValueError("integer is too large")
    if isinstance(value, float) and (not math.isfinite(value) or abs(value) > 1e100):
        raise ValueError("float is too large")
    return value


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return _validate_number(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _validate_number(_UNARY_OPERATORS[type(node.op)](_evaluate(node.operand)))
    if not isinstance(node, ast.BinOp) or type(node.op) not in _BINARY_OPERATORS:
        raise ValueError("unsupported expression")

    left, right = _evaluate(node.left), _evaluate(node.right)
    if isinstance(node.op, ast.Pow):
        if not isinstance(left, int) or not isinstance(right, int) or right < 0 or right > MAX_EXPONENT:
            raise ValueError("unsupported exponent")
        if left and abs(left).bit_length() * right > MAX_INTEGER_BITS:
            raise ValueError("power result is too large")
    return _validate_number(_BINARY_OPERATORS[type(node.op)](left, right))


def calculate(expression: str) -> str:
    """Calculate bounded basic arithmetic, returning a safe user-facing error."""
    if not isinstance(expression, str) or len(expression) > MAX_EXPRESSION_LENGTH:
        return "I couldn't calculate that."
    try:
        tree = ast.parse(expression, mode="eval")
        _validate_tree(tree)
        return str(_evaluate(tree))
    except (ArithmeticError, MemoryError, OverflowError, RecursionError, SyntaxError, TypeError, ValueError):
        return "I couldn't calculate that."
