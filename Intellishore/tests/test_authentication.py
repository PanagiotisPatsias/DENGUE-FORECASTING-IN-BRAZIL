"""Tests for authentication lockout behavior."""

from src.core.authentication import AuthenticationGuard, AuthenticationStatus


def test_fifth_failed_authentication_locks_account_and_blocks_verification():
    """The fifth consecutive failure locks the account and later attempts skip verification."""
    verifier_calls = []

    def verifier(account_id: str, password: str) -> bool:
        verifier_calls.append((account_id, password))
        return password == "correct-password"

    guard = AuthenticationGuard(verifier)

    for _ in range(4):
        result = guard.authenticate("alice", "wrong-password")
        assert result.status is AuthenticationStatus.INVALID_CREDENTIALS

    result = guard.authenticate("alice", "wrong-password")
    assert result.status is AuthenticationStatus.LOCKED
    assert result.is_locked
    assert len(verifier_calls) == 5

    result = guard.authenticate("alice", "correct-password")
    assert result.status is AuthenticationStatus.LOCKED
    assert not result.is_authenticated
    assert len(verifier_calls) == 5


def test_successful_authentication_clears_prior_failed_attempts():
    """A successful login resets failures, requiring five new failures for lockout."""
    guard = AuthenticationGuard(lambda _account_id, password: password == "correct-password")

    for _ in range(4):
        result = guard.authenticate("alice", "wrong-password")
        assert result.status is AuthenticationStatus.INVALID_CREDENTIALS

    result = guard.authenticate("alice", "correct-password")
    assert result.status is AuthenticationStatus.SUCCESS
    assert result.is_authenticated

    for _ in range(4):
        result = guard.authenticate("alice", "wrong-password")
        assert result.status is AuthenticationStatus.INVALID_CREDENTIALS

    result = guard.authenticate("alice", "wrong-password")
    assert result.status is AuthenticationStatus.LOCKED


def test_failed_attempts_and_lockout_are_scoped_to_each_account():
    """Failures for one account do not affect authentication for another account."""
    guard = AuthenticationGuard(lambda _account_id, password: password == "correct-password")

    for _ in range(5):
        guard.authenticate("alice", "wrong-password")

    alice_result = guard.authenticate("alice", "correct-password")
    bob_result = guard.authenticate("bob", "correct-password")

    assert alice_result.status is AuthenticationStatus.LOCKED
    assert bob_result.status is AuthenticationStatus.SUCCESS
