"""Authentication helpers with per-account failed-login lockout tracking."""

from collections.abc import Callable
from dataclasses import dataclass


CredentialVerifier = Callable[[str, str], bool]


@dataclass
class _AccountState:
    """Mutable authentication state held for one account."""

    failed_attempts: int = 0
    locked: bool = False


class AuthenticationService:
    """Authenticate accounts and lock them after consecutive failed attempts.

    State is held in memory for the lifetime of this service instance. The
    credential verifier is supplied by the calling authentication layer.
    """

    MAX_FAILED_ATTEMPTS = 5

    def __init__(self, credential_verifier: CredentialVerifier):
        """Initialize the service with a function that verifies credentials."""
        self._credential_verifier = credential_verifier
        self._account_states: dict[str, _AccountState] = {}

    def authenticate(self, account_id: str, credential: str) -> bool:
        """Return whether credentials authenticate, applying account lockout.

        Locked accounts are denied before credentials are verified. A successful
        authentication clears any prior consecutive failed-attempt count. The
        fifth consecutive failed verification locks the account immediately.
        """
        state = self._account_states.get(account_id)
        if state is not None and state.locked:
            return False

        if self._credential_verifier(account_id, credential):
            self._account_states.pop(account_id, None)
            return True

        if state is None:
            state = _AccountState()
            self._account_states[account_id] = state

        state.failed_attempts += 1
        if state.failed_attempts >= self.MAX_FAILED_ATTEMPTS:
            state.locked = True

        return False

    def is_locked(self, account_id: str) -> bool:
        """Return whether an account is currently locked."""
        state = self._account_states.get(account_id)
        return state is not None and state.locked

    def reset_account(self, account_id: str) -> None:
        """Clear failed attempts and unlock an account for administrative recovery."""
        self._account_states.pop(account_id, None)
