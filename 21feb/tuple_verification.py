"""
Level 1B — Tuple Verification

Checks whether entity-pairs (tuples) in the answer EXIST TOGETHER in the paragraph.
This level ONLY checks CO-OCCURRENCE — whether both entities appear in the
same context in the paragraph.

It does NOT check whether the RELATIONSHIP between them is correct.
Relationship correctness is Level 3A's job (semantic triple verification).

Example that PASSES 1B but FAILS 3A:
  - Paragraph: "Plessy v. Ferguson established the separate but equal doctrine"
  - Answer: "Plessy v. Ferguson overturned the separate but equal doctrine"
  - 1B: PASS — both "Plessy v. Ferguson" and "separate but equal" co-occur in paragraph
  - 3A: FAIL — the relationship (established vs overturned) is wrong
"""

import json
from ollama_client import query_ollama


TUPLE_EXTRACT_AND_VERIFY_PROMPT = """You are checking whether pairs of entities from an answer CO-EXIST in the paragraph.

IMPORTANT: You are ONLY checking if both entities APPEAR TOGETHER in the paragraph.
You are NOT checking if their RELATIONSHIP is correct — that is a different check.

For each entity pair in the answer:
1. Does entity1 appear in the paragraph? 
2. Does entity2 appear in the paragraph?
3. Do they appear in the SAME CONTEXT in the paragraph?

If BOTH entities exist in the paragraph (even if their exact relationship differs), the tuple is VALID for this check.
A tuple is INVALID only if one or both entities do NOT appear in the paragraph at all.

Paragraph:
\"\"\"{paragraph}\"\"\"

Answer:
\"\"\"{answer}\"\"\"

Respond with ONLY a JSON object (no markdown, no extra text):
{{
    "tuples_checked": [
        {{
            "entity1": "...",
            "entity2": "...",
            "both_in_paragraph": true/false,
            "valid": true/false,
            "reason": "brief explanation of whether both entities exist in the paragraph"
        }}
    ]
}}

If there are no meaningful entity pairs to check, return:
{{"tuples_checked": []}}"""


def check_tuple_verification(paragraph: str, answer: str) -> dict:
    """
    Level 1B: Tuple Verification.
    Checks if entity-pairs in the answer co-occur in the paragraph.
    Does NOT verify relationship correctness (that's Level 3A).
    """
    print("\n🔍 Level 1B: Tuple Verification Check")
    print("=" * 55)

    prompt = TUPLE_EXTRACT_AND_VERIFY_PROMPT.format(paragraph=paragraph, answer=answer)
    raw = query_ollama(prompt)

    tuples_checked = []
    invalid_tuples = []

    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            parsed = json.loads(raw[start:end])
            tuples_checked = parsed.get("tuples_checked", [])
    except json.JSONDecodeError:
        print("  ⚠️  Could not parse LLM response for tuple verification.")

    for t in tuples_checked:
        pair = [t.get("entity1", ""), t.get("entity2", "")]
        if t.get("valid", True):
            print(f"  ✅ Valid tuple: {pair} — {t.get('reason', '')}")
        else:
            invalid_tuples.append(t)
            print(f"  ⚠️  Invalid tuple: {pair} — {t.get('reason', '')}")

    if not tuples_checked:
        print("  ℹ️  No entity pairs to verify.")

    hallucinated = len(invalid_tuples) > 0

    if not hallucinated and tuples_checked:
        print("  ✅ All entity pairs co-occur in the paragraph.")

    return {
        "hallucinated": hallucinated,
        "tuples_checked": tuples_checked,
        "invalid_tuples": invalid_tuples,
    }
