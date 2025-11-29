def build_prompt(text):
    return f"""
You are an AI classifier. 
Return ONLY valid JSON. 
NO explanations. NO comments. NO markdown. NO text above or below JSON.

Classify the following contract clause:

\"\"\"{text}\"\"\"\

Return exactly this format:

{{
    "clause_type": "<best label>",
    "risk_score": <number between 0 and 1>
}}
"""