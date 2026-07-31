from app.shared.auth import create_service_token, create_user_token, decode_token


def test_user_token_round_trip():
    token = create_user_token("alice", ["orchestrate"])
    payload = decode_token(token, audience="orchestrator")
    assert payload["sub"] == "alice"
    assert payload["role"] == "user"


def test_service_token_round_trip():
    token = create_service_token("sales-agent")
    payload = decode_token(token, audience="sales-agent")
    assert payload["role"] == "service"
