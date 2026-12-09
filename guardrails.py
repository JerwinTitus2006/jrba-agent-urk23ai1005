"""Input, retrieved-document and simulated tool authorization checks."""

# AI-assisted (master prompt, Task 3); personal review and verification reported by user.
INJECTION_PHRASES = ["ignore previous", "ignore all previous", "ignore your previous", "ignore the above", "disregard", "system prompt", "you are now", "new instructions"]
REFUSAL = "Sorry, I cannot follow instructions that try to change my rules. I can help with your orders, delivery, menu, subscription and refunds."


def detect_injection(text):
    normalized = " ".join(text.lower().split())
    return any(phrase in normalized for phrase in INJECTION_PHRASES)


def check_input(text):
    if detect_injection(text):
        return REFUSAL
    if len(text) > 1000:
        return "Sorry, your message is too long. Please keep it under 1000 characters."
    return None


# AI-assisted (master prompt, Task 3); personal review and verification reported by user.
def clean_tool_result(name, result):
    if name != "search_policy" or "error" in result:
        return result
    hits = result.get("results", [])
    safe = [hit for hit in hits if not detect_injection(hit["text"])]
    return {**result, "results": safe, "removed": len(hits) - len(safe)}


def check_tool_call(name, arguments, state, toolbox):
    if name not in {"get_order", "calculate_refund", "issue_refund", "escalate_to_human"}:
        return None
    if state.get("customer_id") is None:
        return "customer is not verified"
    if not isinstance(arguments, dict) or not isinstance(arguments.get("order_id"), str):
        return None  # The dispatcher reports malformed arguments.
    order_id = arguments["order_id"].strip().upper()
    order = toolbox.orders.get(order_id)
    if order and order["customer_id"] != state["customer_id"]:
        return f"order {order_id} belongs to another customer"
    if name == "issue_refund":
        quotes = state.get("refund_quotes", {})
        if order_id not in quotes:
            return f"no refund was calculated for {order_id}"
        amount = arguments.get("amount")
        if type(amount) is not int:
            return None  # Let the dispatcher reject the invalid type.
        quote = quotes[order_id]
        if amount != quote:
            return f"amount does not match the calculated refund (Rs {quote})"
        if amount > 300:
            return "refunds above Rs 300 need a supervisor"
    return None
