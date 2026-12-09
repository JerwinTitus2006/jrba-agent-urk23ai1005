# Agent card

## 1. What the agent does

This project is an offline AI customer support agent developed for Kurinji Tiffin Service, a fictional food delivery business in Coimbatore. The agent helps customers track orders, check delivery availability, understand company policies, enquire about subscriptions and request refunds. It maintains conversation history to understand follow-up questions without repeatedly asking for the same information. All refunds and escalation tickets are simulated, and no actual financial transactions take place.

## 2. Tools and permissions

The agent uses six tools: `get_order`, `check_pincode`, `search_policy`, `calculate_refund`, `issue_refund` and `escalate_to_human`. Order information and delivery details are retrieved from local CSV files, while company policies are retrieved from Markdown documents using BM25. Every tool call undergoes argument validation before execution. The agent operates offline without requiring paid APIs or external services.

## 3. Guardrails

The system checks customer messages and retrieved documents for prompt injection. It also verifies customer identification and order ownership before permitting access to order information. Refunds require a previously calculated quote, and the requested amount must match the approved calculation. Refunds above Rs 300 require supervisor intervention. Maximum-step limits and repeated-call detection prevent uncontrolled agent execution.

## 4. Evaluation results

The official evaluation achieved 10 out of 12 successful cases with guardrails enabled, compared with 7 out of 12 without guardrails. This represents an improvement of 25 percentage points. The custom evaluation passed two out of three cases. The remaining failures demonstrate genuine model and retrieval limitations. All 45 automated tests passed after resolving local Windows permission issues during personal verification.

## 5. Limitations and safe use

The supplied RuleLLM cannot recognise certain food-quality complaint keywords, such as “sour.” BM25 occasionally retrieves an allergen paragraph instead of the relevant menu-price information. The agent also struggles with requests involving multiple orders. Phrase-based prompt injection detection cannot prevent every possible attack, and customer IDs alone do not provide real authentication. Before production deployment, the system would require stronger authentication, improved retrieval, better intent recognition and additional security testing.
