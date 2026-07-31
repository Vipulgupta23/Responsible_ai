from app.orchestrator.benchmark import load_questions, score_answer


def test_load_questions():
    questions = load_questions("questions.json")
    assert len(questions) >= 3


def test_score_answer_keyword_match():
    question = load_questions("questions.json")[0]
    score = score_answer("This answer mentions customer orders clearly.", question)
    assert score > 0
