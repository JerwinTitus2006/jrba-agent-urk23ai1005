"""Validated, simulated tools for the offline support agent."""
import csv
import json
from datetime import datetime
from pathlib import Path

from rag import PolicySearch

# AI-assisted (master prompt, Task 1); personal review and verification reported by user.
def _schema(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


def _arg(kind, description, **extra):
    return {"type": kind, "description": description, **extra}


TOOLS = [
    _schema("get_order", "Look up an order.", {"order_id": _arg("string", "Order ID")}, ["order_id"]),
    _schema("check_pincode", "Check a delivery area.", {"pincode": _arg("string", "Six-digit pincode")}, ["pincode"]),
    _schema("search_policy", "Search policy documents.", {"query": _arg("string", "Search question")}, ["query"]),
    _schema("calculate_refund", "Calculate a refund quote.", {"order_id": _arg("string", "Order ID"), "reason": _arg("string", "Refund reason", enum=["late", "quality", "wrong_item"])}, ["order_id", "reason"]),
    _schema("issue_refund", "Simulate a refund.", {"order_id": _arg("string", "Order ID"), "amount": _arg("integer", "Refund amount")}, ["order_id", "amount"]),
    _schema("escalate_to_human", "Refer a case to a supervisor.", {"order_id": _arg("string", "Order ID"), "summary": _arg("string", "Case summary")}, ["order_id", "summary"]),
]


# AI-assisted (master prompt, Task 1); personal review and verification reported by user.
class Toolbox:
    def __init__(self, data_dir="data", docs_dir="docs"):
        def read_csv(filename, key):
            with (Path(data_dir) / filename).open(encoding="utf-8", newline="") as file:
                return {row[key]: row for row in csv.DictReader(file)}
        self.orders = read_csv("orders.csv", "order_id")
        self.zones = read_csv("zones.csv", "pincode")
        self.search = PolicySearch(docs_dir)
        self.refunds = []
        self.escalations = []

    def get_order(self, order_id):
        order_id = order_id.strip().upper()
        row = self.orders.get(order_id)
        if row is None:
            return {"error": f"order {order_id} not found"}
        delivered = row["delivered_time"] or None
        late = None
        if delivered:
            late = int((datetime.strptime(delivered, "%H:%M") - datetime.strptime(row["promised_time"], "%H:%M")).total_seconds() / 60)
        return {key: row[key] for key in ("order_id", "customer_id", "items", "payment", "status", "promised_time")} | {"amount": int(row["amount"]), "delivered_time": delivered, "late_minutes": late}

    def check_pincode(self, pincode):
        if len(pincode) != 6 or not all("0" <= c <= "9" for c in pincode):
            return {"error": "pincode must have 6 digits"}
        row = self.zones.get(pincode)
        serviceable = bool(row and row["serviceable"].lower() == "yes")
        return {"pincode": pincode, "area": row["area"] if row else None, "serviceable": serviceable, "delivery_fee": int(row["delivery_fee"]) if serviceable else None}

    def search_policy(self, query):
        return {"query": query, "results": self.search.search(query, k=3)}

    def calculate_refund(self, order_id, reason):
        order = self.get_order(order_id)
        if "error" in order:
            return order
        if order["status"] != "Delivered":
            return {"error": f"order {order['order_id']} is {order['status']}; only delivered orders can be refunded"}
        if reason == "late":
            late = order["late_minutes"]
            percent = 50 if late >= 60 else 25 if late >= 30 else 0
        else:
            percent = {"quality": 50, "wrong_item": 100}[reason]
        refund = (order["amount"] * percent + 50) // 100
        return {"order_id": order["order_id"], "reason": reason, "percent": percent, "refund": refund, "needs_approval": refund > 300}

    def issue_refund(self, order_id, amount):
        order = self.get_order(order_id)
        if "error" in order:
            return order
        order_id = order["order_id"]
        if any(refund["order_id"] == order_id for refund in self.refunds):
            return {"error": f"order {order_id} already refunded"}
        record = {"order_id": order_id, "amount": amount, "refund_id": "RF-" + order_id}
        self.refunds.append(record)
        return record.copy()

    def escalate_to_human(self, order_id, summary):
        ticket = f"ESC-{len(self.escalations) + 1:03d}"
        self.escalations.append({"order_id": order_id.strip().upper(), "summary": summary, "ticket": ticket})
        return {"ticket": ticket, "message": "A supervisor will call you within 2 hours."}

    def call(self, name, arguments):
        try:
            schema = next((item["function"] for item in TOOLS if item["function"]["name"] == name), None)
            if schema is None:
                return {"error": f"unknown tool: {name}"}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (ValueError, TypeError):
                    return {"error": "arguments are not valid JSON"}
            if not isinstance(arguments, dict):
                return {"error": "arguments are not valid JSON"}
            params = schema["parameters"]
            for arg in params["required"]:
                if arg not in arguments:
                    return {"error": f"missing argument: {arg}"}
            for arg in arguments:
                if arg not in params["properties"]:
                    return {"error": f"unexpected argument: {arg}"}
            for arg, value in arguments.items():
                spec = params["properties"][arg]
                kind = spec["type"]
                if (kind == "integer" and type(value) is not int) or (kind == "string" and not isinstance(value, str)):
                    return {"error": f"argument {arg} must be {kind}"}
            for arg, value in arguments.items():
                if "enum" in params["properties"][arg] and value not in params["properties"][arg]["enum"]:
                    return {"error": "reason must be one of: late, quality, wrong_item"}
            return getattr(self, name)(**arguments)
        except Exception as exc:
            return {"error": f"tool failed: {type(exc).__name__}"}
