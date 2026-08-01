"""Unit tests for authentication account lockout behavior."""

from src.core.authentication import AuthenticationService


def test_fifth_consecutive_failure_locks_account():
    service = AuthenticationService(lambda account_id, credential: False)

    for _ in range(4):
        assert service.authenticate("alice", "incorrect-password") is False
        assert service.is_locked("alice") is False

    assert service.authenticate("alice", "incorrect-password") is False
    assert service.is_locked("alice") is True


def test_successful_login_resets_failed_attempt_counter():
    def verifier(account_id: str, credential: str) -> bool:
        return credential == "correct-password"

    service = AuthenticationService(verifier)

    for _ in range(3):
        assert service.authenticate("alice", "incorrect-password") is False

    assert service.authenticate("alice", "correct-password") is True

    for _ in range(4):
        assert service.authenticate("alice", "incorrect-password") is False
        assert service.is_locked("alice") is False

    assert service.authenticate("alice", "incorrect-password") is False
    assert service.is_locked("alice") is True


def test_locked_account_is_denied_without_verifying_valid_credentials():
    verifier_calls = []

    def verifier(account_id: str, credential: str) -> bool:
        verifier_calls.append((account_id, credential))
        return credential == "correct-password"

    service = AuthenticationService(verifier)

    for _ in range(5):
        assert service.authenticate("alice", "incorrect-password") is False

    assert service.is_locked("alice") is True
    assert service.authenticate("alice", "correct-password") is False
    assert verifier_calls == [("alice", "incorrect-password")] * 5


def test_failed_attempts_are_isolated_by_account():
    service = AuthenticationService(lambda account_id, credential: False)

    for _ in range(4):
        assert service.authenticate("alice", "incorrect-password") is False

    assert service.authenticate("bob", "incorrect-password") is False
    assert service.is_locked("alice") is False
    assert service.is_locked("bob") is False

    assert service.authenticate("alice", "incorrect-password") is False
    assert service.is_locked("alice") is True
    assert service.is_locked("bob") is False
