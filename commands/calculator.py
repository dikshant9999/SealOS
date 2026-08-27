def calculate(expression: str):
    try:
        return str(eval(expression))
    except Exception:
        return "I couldn't calculate that."