"""
Level 1A — Out-of-Context Entity Hallucination Detection

Extracts named entities from the paragraph and the answer.
Flags any entity in the answer that does NOT appear in the paragraph.

This level ONLY checks entity existence — not whether relationships are correct.
"""

import json
from ollama_client import query_ollama


ENTITY_EXTRACTION_PROMPT = """You are a strict named-entity extractor.
Extract ONLY proper named entities (people, organizations, locations, events, specific dates/years, product names, titles of works) from the text below.

Do NOT extract common nouns, adjectives, or generic descriptions.

Return ONLY a JSON array of strings. No explanation, no markdown.

Text:
\"\"\"{text}\"\"\"

Output: ["entity1", "entity2", ...]"""


def _extract_entities(text: str) -> list[str]:
    """Use the LLM to extract named entities from a piece of text."""
    prompt = ENTITY_EXTRACTION_PROMPT.format(text=text)
    raw = query_ollama(prompt)

    try:
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start != -1 and end > start:
            entities = json.loads(raw[start:end])
            return [e.strip() for e in entities if isinstance(e, str) and e.strip()]
    except json.JSONDecodeError:
        pass

    return []


def _is_entity_in_paragraph(entity: str, paragraph: str, para_entities: list[str]) -> bool:
    """
    Check if an entity is present in the paragraph — either as a direct
    substring match (case-insensitive) or as a match in the extracted entity list.
    """
    entity_lower = entity.lower().strip()
    para_lower = paragraph.lower()

    # Direct substring in paragraph text
    if entity_lower in para_lower:
        return True

    # Match against extracted paragraph entities
    for pe in para_entities:
        pe_lower = pe.lower().strip()
        if entity_lower == pe_lower:
            return True
        # Partial overlap (e.g. "Steve Jobs" matches "Steve Jobs")
        if entity_lower in pe_lower or pe_lower in entity_lower:
            return True

    return False


def check_entity_hallucination(paragraph: str, answer: str) -> dict:
    """
    Level 1A: Detect out-of-context entity hallucination.
    Checks if the answer contains named entities that are NOT present in the paragraph.
    """
    print("\n🔍 Level 1A: Out-of-Context Entity Hallucination Check")
    print("=" * 55)

    para_entities = _extract_entities(paragraph)
    answer_entities = _extract_entities(answer)

    print(f"  Paragraph entities: {para_entities}")
    print(f"  Answer entities:    {answer_entities}")

    out_of_context = [
        e for e in answer_entities
        if not _is_entity_in_paragraph(e, paragraph, para_entities)
    ]

    hallucinated = len(out_of_context) > 0

    if hallucinated:
        print(f"  ⚠️  Out-of-context entities: {out_of_context}")
    else:
        print("  ✅ All answer entities exist in the paragraph.")

    return {
        "hallucinated": hallucinated,
        "paragraph_entities": para_entities,
        "answer_entities": answer_entities,
        "out_of_context_entities": out_of_context,
    }
