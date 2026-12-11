import ast
import math
import operator
from typing import Any, Dict

from backend.app.agents.tools.base import AgentContext, AgentTool, ToolExecutionResult

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def safe_eval_math(expression: str) -> float:
    """Safely evaluate arithmetic expressions via AST whitelist without eval/exec."""
    cleaned = (expression or "").strip()
    if not cleaned or len(cleaned) > 300:
        raise ValueError("Expression must be 1-300 characters.")

    tree = ast.parse(cleaned, mode="eval")

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Only numeric constants are allowed.")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in _SAFE_CONSTANTS:
                return float(_SAFE_CONSTANTS[node.id])
            raise ValueError(f"Unknown identifier '{node.id}'.")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                left = _eval_node(node.left)
                right = _eval_node(node.right)
                if abs(right) > 100 or abs(left) > 1e6:
                    raise ValueError("Exponent magnitude exceeds safe limit.")
                return float(left**right)
            if type(node.op) in _BIN_OPS:
                left = _eval_node(node.left)
                right = _eval_node(node.right)
                return float(_BIN_OPS[type(node.op)](left, right))
            raise ValueError("Unsupported binary operator.")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS or node.keywords:
                raise ValueError("Unsupported function call.")
            args = [_eval_node(a) for a in node.args[:4]]
            return float(_SAFE_FUNCS[node.func.id](*args))
        raise ValueError("Unsupported syntax in mathematical expression.")

    return _eval_node(tree)


class CalculatorTool(AgentTool):
    name = "calculator"
    description = "Evaluate precise numeric math expressions using arithmetic and math functions (sqrt, log, round, etc.)."
    risk_level = "compute_safe"
    requires_approval = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression such as '(1450 * 0.0002) / 1000' or 'sqrt(144) + 5'.",
            }
        },
        "required": ["expression"],
    }

    async def execute(self, args: Dict[str, Any], ctx: AgentContext) -> ToolExecutionResult:
        expr = str(args.get("expression") or "").strip()
        try:
            val = safe_eval_math(expr)
            if val.is_integer():
                formatted = str(int(val))
            else:
                formatted = f"{val:.8g}"
            return ToolExecutionResult(ok=True, output=f"{expr} = {formatted}")
        except Exception as exc:
            return ToolExecutionResult(ok=False, output=f"Calculator error: {exc}")
