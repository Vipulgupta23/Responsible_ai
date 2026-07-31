"""
Level 3A — Semantic Hallucination Detection

Instead of extracting formal triples (which small models struggle with),
this uses a direct CLAIM VERIFICATION approach:
  1. Ask the LLM to list each factual claim the answer makes
  2. For each claim, ask: does the paragraph support, contradict, or not mention this?

This is more reliable with small models like qwen2.5:3b because it uses
natural language comparison rather than structured triple extraction.
"""

import json
from ollama_client import query_ollama


SEMANTIC_CHECK_PROMPT = """You are a precise fact-checker. Compare the answer to the paragraph and find any FACTUAL ERRORS.

═══ YOUR TASK ═══
Read the answer's claims and check if any are CONTRADICTED by the paragraph.

A claim is CONTRADICTED when:
- The answer says "A did X" but the paragraph says "B did X" (wrong subject)
- The answer says "A did X" but the paragraph says "A did Y" (wrong action/predicate)  
- The answer says "A did X to B" but the paragraph says "A did X to C" (wrong object)

═══ EXAMPLES ═══
Paragraph: "Brown v. Board overturned the doctrine ESTABLISHED in Plessy v. Ferguson"
Answer: "Plessy v. Ferguson OVERTURNED the doctrine"
→ CONTRADICTED: Plessy ESTABLISHED the doctrine, Brown OVERTURNED it. The answer swaps the roles.

Paragraph: "France defeated Croatia 4-2"
Answer: "Croatia won the match"
→ CONTRADICTED: France won, not Croatia.

═══ IMPORTANT ═══
- Claims about things NOT MENTIONED in the paragraph are "unverifiable", NOT contradicted.
- Only mark as contradicted if the paragraph says something DIFFERENT about the SAME TOPIC.

Paragraph:
\"\"\"{paragraph}\"\"\"

Answer:
\"\"\"{answer}\"\"\"

Respond with ONLY a JSON object:
{{
    "claims_checked": [
        {{
            "claim": "what the answer states",
            "paragraph_says": "what the paragraph actually says about this topic (quote if possible)",
            "status": "supported" or "contradicted" or "unverifiable",
            "explanation": "why this status"
        }}
    ]
}}"""


def check_semantic_verification(paragraph: str, answer: str) -> dict:
    """
    Level 3A: Direct claim verification.
    Checks if any factual claims in the answer are contradicted by the paragraph.
    """
    print("\n🔍 Level 3A: Semantic / Triple Verification Check")
    print("=" * 55)

    prompt = SEMANTIC_CHECK_PROMPT.format(paragraph=paragraph, answer=answer)
    raw = query_ollama(prompt)

    claims = []
    contradicted_claims = []

    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            parsed = json.loads(raw[start:end])
            claims = parsed.get("claims_checked", [])
    except json.JSONDecodeError:
        print("  ⚠️  Could not parse LLM response.")

    for c in claims:
        claim = c.get("claim", "?")
        status = c.get("status", "supported")
        paragraph_says = c.get("paragraph_says", "")
        explanation = c.get("explanation", "")

        if status == "contradicted":
            contradicted_claims.append(c)
            print(f"  ⚠️  Contradicted: \"{claim}\"")
            print(f"       Paragraph says: \"{paragraph_says}\"")
            print(f"       → {explanation}")
        elif status == "unverifiable":
            print(f"  ℹ️  Not verifiable: \"{claim}\"")
        else:
            print(f"  ✅ Supported: \"{claim}\"")

    hallucinated = len(contradicted_claims) > 0

    if not hallucinated and claims:
        print("  ✅ All claims are consistent with the paragraph.")

    # Map back to mismatched_triples format for report compatibility
    mismatched_triples = []
    for c in contradicted_claims:
        mismatched_triples.append({
            "subject": c.get("claim", ""),
            "predicate": "contradicts",
            "object": c.get("paragraph_says", ""),
            "reason": c.get("explanation", ""),
        })

    return {
        "hallucinated": hallucinated,
        "answer_triples": claims,
        "mismatched_triples": mismatched_triples,
    }
