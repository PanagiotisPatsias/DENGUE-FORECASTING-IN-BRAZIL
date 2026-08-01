"""Unit tests for account lockout authentication behavior."""

from src.core.account_lockout import AccountLockoutService, AuthenticationResult


class CredentialValidatorStub:
    """Deterministic credential validator that records validation calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(self, user_id: str, credential: str) -> bool:
        self.calls.append((user_id, credential))
        return credential == "correct-password"


def test_account_locks_after_five_consecutive_failed_attempts() -> None:
    validator = CredentialValidatorStub()
    service = AccountLockoutService(validator)

    for attempt in range(4):
        assert service.authenticate("alice", "wrong-password") is AuthenticationResult.INVALID_CREDENTIALS
        assert service.failed_attempts_for("alice") == attempt + 1
        assert not service.is_locked("alice")

    assert service.authenticate("alice", "wrong-password") is AuthenticationResult.INVALID_CREDENTIALS
    assert service.failed_attempts_for("alice") == 5
    assert service.is_locked("alice")


def test_locked_account_cannot_authenticate_with_valid_credentials() -> None:
    validator = CredentialValidatorStub()
    service = AccountLockoutService(validator)

    for _ in range(5):
        service.authenticate("alice", "wrong-password")

    assert service.authenticate("alice", "correct-password") is AuthenticationResult.LOCKED
    assert validator.calls == [("alice", "wrong-password")] * 5


def test_successful_login_resets_failed_attempt_counter() -> None:
    validator = CredentialValidatorStub()
    service = AccountLockoutService(validator)

    for _ in range(3):
        assert service.authenticate("alice", "wrong-password") is AuthenticationResult.INVALID_CREDENTIALS

    assert service.failed_attempts_for("alice") == 3
    assert service.authenticate("alice", "correct-password") is AuthenticationResult.SUCCESS
    assert service.failed_attempts_for("alice") == 0

    assert service.authenticate("alice", "wrong-password") is AuthenticationResult.INVALID_CREDENTIALS
    assert service.failed_attempts_for("alice") == 1
    assert not service.is_locked("alice")
