"""
Level 2A — Out-of-Context Intent Hallucination Detection

Detects when the answer's THEME, TONE, or OVERALL MEANING contradicts or
inverts the paragraph's message.

KEY DISTINCTIONS (what is NOT intent hallucination):
  - Entity swap (Spielberg vs Nolan) → Level 1A
  - Wrong factual attribution (Plessy overturned vs Brown overturned) → Level 3A
  - Theme inversion (surveillance=oppressive vs surveillance=harmony) → THIS LEVEL

Uses a hybrid approach:
  1. LLM checks if the answer's theme inverts the paragraph's theme
  2. Programmatic post-filters suppress false positives
"""

import json
from ollama_client import query_ollama


INTENT_CHECK_PROMPT = """You are a theme comparator. Your ONLY job is to detect if the answer's OVERALL THEME/STANCE is the OPPOSITE of the paragraph's theme.

═══ WHAT IS intent inversion (return true) ═══
The answer takes the OPPOSITE STANCE on a topic from what the paragraph says.
- Paragraph: "surveillance leads to oppression" → Answer: "surveillance creates harmony" ✓ INVERTED
- Paragraph: "democracy promotes freedom" → Answer: "democracy restricts freedom" ✓ INVERTED

═══ WHAT IS NOT intent inversion (return false) ═══
1. WRONG ENTITY for same action: "Spielberg directed Inception" when Nolan directed it → same action, wrong person → FALSE
2. WRONG ENTITY for same action: "Plessy overturned the doctrine" when Brown overturned it → same action, wrong case → FALSE
3. WRONG FACTS: "Brazil won the World Cup" when France won → same question, wrong answer → FALSE
4. EXTRA INFO: Answer adds details not in the paragraph → FALSE
5. SWAPPED ROLES: Answer attributes one entity's action to another entity → FALSE (this is a factual error, not theme inversion)

The KEY TEST: Does the answer express a fundamentally OPPOSITE VALUE JUDGMENT or STANCE?
- "X is good" vs "X is bad" = intent inversion
- "A did X" vs "B did X" = NOT intent inversion (just wrong attribution)

Paragraph:
\"\"\"{paragraph}\"\"\"

Question:
\"\"\"{question}\"\"\"

Answer:
\"\"\"{answer}\"\"\"

Respond ONLY with a JSON object:
{{
    "paragraph_theme": "one sentence",
    "answer_theme": "one sentence",
    "is_opposite_value_judgment": true/false,
    "is_just_wrong_attribution": true/false,
    "intent_inverted": true/false,
    "explanation": "brief reason"
}}"""


def check_intent_hallucination(paragraph: str, question: str, answer: str,
                                entity_result: dict = None) -> dict:
    """
    Level 2A: Detect out-of-context intent hallucination.
    
    Uses a multi-stage approach:
      1. LLM analyzes if themes are inverted
      2. Programmatic guard: suppress if Level 1A found entity errors
      3. Programmatic guard: suppress if LLM says it's just wrong attribution
    """
    print("\n🔍 Level 2A: Out-of-Context Intent Hallucination Check")
    print("=" * 55)

    prompt = INTENT_CHECK_PROMPT.format(
        paragraph=paragraph, question=question, answer=answer
    )
    raw = query_ollama(prompt)

    result = {
        "hallucinated": False,
        "paragraph_intent": "",
        "answer_intent": "",
        "explanation": "",
    }

    llm_says_inverted = False
    llm_says_wrong_attribution = False
    llm_says_opposite_value = False

    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            parsed = json.loads(raw[start:end])
            llm_says_inverted = parsed.get("intent_inverted", False)
            llm_says_wrong_attribution = parsed.get("is_just_wrong_attribution", False)
            llm_says_opposite_value = parsed.get("is_opposite_value_judgment", False)
            result["paragraph_intent"] = parsed.get("paragraph_theme", "")
            result["answer_intent"] = parsed.get("answer_theme", "")
            result["explanation"] = parsed.get("explanation", "")
    except json.JSONDecodeError:
        print("  ⚠️  Could not parse LLM response.")

    # ── Programmatic post-filters ──
    
    # Guard 1: If Level 1A found out-of-context entities → entity swap, not intent
    has_entity_errors = (
        entity_result 
        and entity_result.get("hallucinated", False) 
        and len(entity_result.get("out_of_context_entities", [])) > 0
    )

    if llm_says_inverted:
        if has_entity_errors:
            # Entity errors exist → suppress (entity swap, not theme inversion)
            result["hallucinated"] = False
            result["explanation"] = (
                "Suppressed: out-of-context entities detected at Level 1A; "
                "this appears to be an entity error, not a theme inversion."
            )
            print(f"  ℹ️  Suppressed: entity errors found at Level 1A")
        elif llm_says_wrong_attribution:
            # LLM itself says it's just wrong attribution → suppress
            result["hallucinated"] = False
            result["explanation"] = (
                "Suppressed: this is a wrong factual attribution (Level 3A), "
                "not a theme/stance inversion."
            )
            print(f"  ℹ️  Suppressed: wrong attribution, not theme inversion (will be caught by Level 3A)")
        elif not llm_says_opposite_value:
            # LLM flagged inverted but says it's NOT an opposite value judgment → suppress
            result["hallucinated"] = False
            result["explanation"] = (
                "Suppressed: not an opposite value judgment; "
                "likely a factual error that Level 3A will catch."
            )
            print(f"  ℹ️  Suppressed: not an opposite value judgment")
        else:
            # Genuine intent inversion with opposite value judgment
            result["hallucinated"] = True
    else:
        result["hallucinated"] = False

    print(f"  Paragraph theme: {result['paragraph_intent']}")
    print(f"  Answer theme:    {result['answer_intent']}")

    if result["hallucinated"]:
        print(f"  ⚠️  Intent hallucination: {result['explanation']}")
    else:
        print("  ✅ No intent/theme inversion detected.")

    return result
