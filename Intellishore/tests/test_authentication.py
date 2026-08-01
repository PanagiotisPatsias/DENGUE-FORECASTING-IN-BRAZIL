"""Unit tests for authentication account lockout behavior."""

from src.core.authentication import AuthenticationService, AuthenticationStatus


def test_five_consecutive_failed_authentications_lock_the_account():
    """The fifth consecutive failed authentication locks the account."""
    service = AuthenticationService(lambda account_identifier, credentials: False)

    for expected_attempts in range(1, 5):
        result = service.authenticate("alice", "incorrect")

        assert result.status is AuthenticationStatus.INVALID_CREDENTIALS
        assert result.failed_attempts == expected_attempts
        assert service.is_locked("alice") is False

    result = service.authenticate("alice", "incorrect")

    assert result.status is AuthenticationStatus.LOCKED
    assert result.failed_attempts == 5
    assert service.failed_attempts("alice") == 5
    assert service.is_locked("alice") is True


def test_successful_authentication_resets_prior_failed_attempt_state():
    """A valid login clears failures so the next failure starts at one."""
    service = AuthenticationService(
        lambda account_identifier, credentials: credentials == "correct-password"
    )

    service.authenticate("alice", "incorrect")
    service.authenticate("alice", "incorrect")
    assert service.failed_attempts("alice") == 2

    successful_result = service.authenticate("alice", "correct-password")

    assert successful_result.status is AuthenticationStatus.AUTHENTICATED
    assert successful_result.failed_attempts == 0
    assert service.failed_attempts("alice") == 0

    failed_result = service.authenticate("alice", "incorrect")

    assert failed_result.status is AuthenticationStatus.INVALID_CREDENTIALS
    assert failed_result.failed_attempts == 1
    assert service.failed_attempts("alice") == 1


def test_locked_account_is_rejected_before_credential_verification():
    """Locked accounts cannot authenticate, even with valid credentials."""
    verifier_calls = []

    def credential_verifier(account_identifier, credentials):
        verifier_calls.append((account_identifier, credentials))
        return credentials == "correct-password"

    service = AuthenticationService(credential_verifier)

    for _ in range(5):
        service.authenticate("alice", "incorrect")

    calls_before_locked_request = len(verifier_calls)
    result = service.authenticate("alice", "correct-password")

    assert result.status is AuthenticationStatus.LOCKED
    assert result.failed_attempts == 5
    assert len(verifier_calls) == calls_before_locked_request
