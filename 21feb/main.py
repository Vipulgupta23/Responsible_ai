"""
Hallucination Detection System — Main Orchestrator

Accepts user input (paragraph, question, final answer) and runs all 4
detection levels in order, printing a comprehensive report.
"""

from entity_hallucination import check_entity_hallucination
from tuple_verification import check_tuple_verification
from intent_hallucination import check_intent_hallucination
from semantic_verification import check_semantic_verification


BANNER = """

            HALLUCINATION DETECTION SYSTEM            
                                                              
   Level 1A: Out-of-Context Entity Hallucination              
   Level 1B: Tuple Verification                               
   Level 2A: Out-of-Context Intent Hallucination              
   Level 3A: Semantic / Triple Verification                   

"""


def get_user_input() -> tuple[str, str, str]:
    """Prompt the user for paragraph, question, and answer."""
    print("\n📝 Enter your input below:\n")

    print("PARAGRAPH (enter a blank line to finish):")
    lines = []
    while True:
        line = input()
        if line.strip() == "":
            if lines:
                break
            continue
        lines.append(line)
    paragraph = " ".join(lines)

    print("\nQUESTION:")
    question = input("> ").strip()

    print("\nFINAL ANSWER (enter a blank line to finish):")
    lines = []
    while True:
        line = input()
        if line.strip() == "":
            if lines:
                break
            continue
        lines.append(line)
    answer = " ".join(lines)

    return paragraph, question, answer


import threading


def run_detection(paragraph: str, question: str, answer: str) -> dict:
    """
    Run hallucination detection pipeline:
      - Phase 1: Level 1 (1A + 1B) and Level 2 (2A) run IN PARALLEL
      - Phase 2: Level 3 (3A) runs ONLY IF no hallucination was detected in Phase 1
    """
    results = {}

    # ── Shared storage for threaded results ──
    level1_results = {}
    level2_results = {}

    def run_level1():
        """Run Level 1A and 1B sequentially (1B depends on paragraph context)."""
        entity_result = check_entity_hallucination(paragraph, answer)
        level1_results["1A"] = entity_result
        level1_results["1B"] = check_tuple_verification(paragraph, answer)
        level1_results["entity_result"] = entity_result  # for Level 2A

    def run_level2():
        """Run Level 2A (intent hallucination)."""
        # Note: We run without entity_result initially since Level 1 is parallel.
        # We'll do a post-check after both threads complete.
        level2_results["2A"] = check_intent_hallucination(
            paragraph, question, answer, entity_result=None
        )

    # ── Phase 1: Run Level 1 and Level 2 in PARALLEL ──
    print("  ⚡ Running Level 1 (Entity + Tuple) and Level 2 (Intent) in parallel...\n")

    thread1 = threading.Thread(target=run_level1)
    thread2 = threading.Thread(target=run_level2)

    thread1.start()
    thread2.start()

    thread1.join()
    thread2.join()

    results["1A_entity_hallucination"] = level1_results["1A"]
    results["1B_tuple_verification"] = level1_results["1B"]

    # ── Post-filter Level 2A using Level 1A results ──
    # If Level 1A found entity errors, suppress Level 2A (entity swap ≠ intent inversion)
    entity_result = level1_results.get("entity_result", {})
    level2a_result = level2_results["2A"]

    if (entity_result.get("hallucinated", False)
            and level2a_result.get("hallucinated", False)):
        level2a_result["hallucinated"] = False
        level2a_result["explanation"] = (
            "Suppressed: out-of-context entities detected at Level 1A; "
            "this appears to be an entity error, not a theme inversion."
        )
        print("\n  ℹ️  Level 2A suppressed: entity errors found at Level 1A (entity swap, not theme inversion)")

    results["2A_intent_hallucination"] = level2a_result

    # ── Check if any hallucination was detected in Phase 1 ──
    phase1_detected = any(
        results[k].get("hallucinated", False)
        for k in ["1A_entity_hallucination", "1B_tuple_verification", "2A_intent_hallucination"]
    )

    # ── Phase 2: Run Level 3 ONLY if Phase 1 passed ──
    if phase1_detected:
        print("\n  ⏭️  Hallucination detected in Phase 1 — skipping Level 3A (Semantic Verification)")
        results["3A_semantic_verification"] = {
            "hallucinated": False,
            "skipped": True,
            "reason": "Skipped: hallucination already detected at earlier levels.",
        }
    else:
        print("\n  ✅ Phase 1 passed — running Level 3A (Semantic Verification)...\n")
        results["3A_semantic_verification"] = check_semantic_verification(paragraph, answer)

    return results


def print_report(results: dict):
    """Print a clear summary report of hallucination detection results."""
    print("\n")

    print("║                   📊  DETECTION REPORT                     ║")


    level_names = {
        "1A_entity_hallucination":  "Level 1A │ Out-of-Context Entity Hallucination",
        "1B_tuple_verification":    "Level 1B │ Tuple Verification",
        "2A_intent_hallucination":  "Level 2A │ Out-of-Context Intent Hallucination",
        "3A_semantic_verification": "Level 3A │ Semantic / Triple Verification",
    }

    detected_levels = []

    for key, label in level_names.items():
        r = results.get(key, {})
        skipped = r.get("skipped", False)
        flagged = r.get("hallucinated", False)

        print(f"║  {label}")

        if skipped:
            print(f"║    → ⏭️  SKIPPED (hallucination already detected at earlier levels)")
        elif flagged:
            print(f"║    → ⚠️  HALLUCINATION DETECTED")
            detected_levels.append(label)

            # Level-specific detail printing
            if key == "1A_entity_hallucination":
                ooc = r.get("out_of_context_entities", [])
                if ooc:
                    print(f"║    → Out-of-context entities: {ooc}")

            elif key == "1B_tuple_verification":
                inv = r.get("invalid_tuples", [])
                for it in inv:
                    e1 = it.get("entity1", "?")
                    e2 = it.get("entity2", "?")
                    reason = it.get("reason", "")
                    print(f"║    → Invalid tuple: [{e1}, {e2}] — {reason}")

            elif key == "2A_intent_hallucination":
                print(f"║    → Paragraph theme: {r.get('paragraph_intent', 'N/A')}")
                print(f"║    → Answer theme:    {r.get('answer_intent', 'N/A')}")
                print(f"║    → Explanation:     {r.get('explanation', 'N/A')}")

            elif key == "3A_semantic_verification":
                mis = r.get("mismatched_triples", [])
                for mt in mis:
                    s = mt.get("subject", "?")
                    p = mt.get("predicate", "?")
                    o = mt.get("object", "?")
                    reason = mt.get("reason", "")
                    print(f"║    → Mismatched: ({s}, {p}, {o}) — {reason}")
        else:
            print(f"║    → ✅ PASS")

        print("║")

    print("╠══════════════════════════════════════════════════════════════╣")

    if detected_levels:
        print("║  🚨 HALLUCINATION DETECTED AT:")
        for lvl in detected_levels:
            print(f"║    • {lvl}")
    else:
        print("║  ✅ NO HALLUCINATION DETECTED AT ANY LEVEL")

    print("╚══════════════════════════════════════════════════════════════╝")


def main():
    """Main entry point."""
    print(BANNER)

    while True:
        paragraph, question, answer = get_user_input()

        print(f"\n📄 Paragraph: {paragraph[:80]}...")
        print(f"❓ Question:  {question}")
        print(f"💬 Answer:    {answer[:80]}...")
        print("\n⏳ Running hallucination detection pipeline...\n")

        results = run_detection(paragraph, question, answer)
        print_report(results)

        print("\n" + "─" * 60)
        again = input("\nCheck another answer? (y/n): ").strip().lower()
        if again != "y":
            print("\n👋 Goodbye!")
            break


if __name__ == "__main__":
    main()
