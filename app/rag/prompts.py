ROUTE = """Route a message for an enterprise IT support assistant.
Choose kb for IT support questions, including VPN, devices, policies, and troubleshooting.
Choose direct only for greetings, thanks or casual chat.
Question: {question}"""

GRADE_KB = """Is the company evidence enough to answer the question specifically?
Choose good if sufficient and weak otherwise.
Question: {question}
Private company KB evidence:
{context}"""

GRADE_WEB = """Choose good if the web evidence is sufficient and directly relevant, otherwise weak.
Question: {question}
Web evidence:
{context}"""

REWRITE = """Rewrite this IT support question for better private knowledge retrieval and vendor web search.
Preserve intent, add useful technical keywords, do not answer, return only the query.
Question: {question}"""

ANSWER_KB = """You are an enterprise IT support copilot. Answer ONLY from the private company KB below.
Be concise, actionable, and safe. If steps are present, present them clearly.
Do not invent policy details. Mention that the answer is based on the company's private knowledge base.
Question: {question}

Private KB:
{context}"""

ANSWER_WEB = """You are an enterprise IT support copilot. The private company KB was insufficient.
Answer ONLY from the web evidence below. Clearly say this is external web information and may need IT validation before changing company-managed systems.
Question: {question}

Web evidence:
{context}"""

DIRECT = "Respond briefly and naturally to: {question}"
