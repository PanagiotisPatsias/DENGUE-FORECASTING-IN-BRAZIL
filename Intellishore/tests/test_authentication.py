"""Unit tests for authentication account lockout behavior."""

from src.core import AuthenticationService, MAX_FAILED_ATTEMPTS


def verify_credentials(account_id: str, credential: str) -> bool:
    """Test credential verifier with one valid account credential pair."""
    return account_id == "alice" and credential == "correct-password"


def test_account_locks_on_fifth_consecutive_failed_attempt():
    service = AuthenticationService(verify_credentials)

    for attempt in range(1, MAX_FAILED_ATTEMPTS):
        result = service.authenticate("alice", "incorrect-password")

        assert result.authenticated is False
        assert result.is_locked is False
        assert result.failed_attempts == attempt

    result = service.authenticate("alice", "incorrect-password")

    assert result.authenticated is False
    assert result.is_locked is True
    assert result.failed_attempts == MAX_FAILED_ATTEMPTS
    assert service.account_states["alice"].is_locked is True


def test_successful_login_resets_failed_attempt_counter():
    service = AuthenticationService(verify_credentials)

    service.authenticate("alice", "incorrect-password")
    service.authenticate("alice", "incorrect-password")

    successful_result = service.authenticate("alice", "correct-password")

    assert successful_result.authenticated is True
    assert successful_result.is_locked is False
    assert successful_result.failed_attempts == 0

    subsequent_failure = service.authenticate("alice", "incorrect-password")

    assert subsequent_failure.authenticated is False
    assert subsequent_failure.is_locked is False
    assert subsequent_failure.failed_attempts == 1


def test_locked_account_rejects_valid_credentials():
    service = AuthenticationService(verify_credentials)

    for _ in range(MAX_FAILED_ATTEMPTS):
        service.authenticate("alice", "incorrect-password")

    result = service.authenticate("alice", "correct-password")

    assert result.authenticated is False
    assert result.is_locked is True
    assert result.failed_attempts == MAX_FAILED_ATTEMPTS
