"""Authentication domain rules for account lockout handling."""

from dataclasses import dataclass
from typing import Callable


MAX_FAILED_ATTEMPTS = 5


@dataclass
class AccountState:
    """Mutable authentication state maintained for one account."""

    failed_attempts: int = 0
    is_locked: bool = False


@dataclass(frozen=True)
class AuthenticationResult:
    """The outcome of an authentication attempt."""

    authenticated: bool
    is_locked: bool
    failed_attempts: int


class AuthenticationService:
    """Authenticate accounts while applying consecutive-failure lockout rules."""

    def __init__(
        self,
        credential_verifier: Callable[[str, str], bool],
        account_states: dict[str, AccountState] | None = None,
    ):
        """
        Initialize the service with explicit credential and state dependencies.

        Args:
            credential_verifier: Callable that verifies an account identifier and credential.
            account_states: Mutable per-account state, optionally seeded by a caller.
        """
        self.credential_verifier = credential_verifier
        self.account_states = account_states if account_states is not None else {}

    def authenticate(self, account_id: str, credential: str) -> AuthenticationResult:
        """Authenticate an account and update its lockout state."""
        state = self.account_states.setdefault(account_id, AccountState())

        if state.is_locked:
            return AuthenticationResult(
                authenticated=False,
                is_locked=True,
                failed_attempts=state.failed_attempts,
            )

        if self.credential_verifier(account_id, credential):
            state.failed_attempts = 0
            return AuthenticationResult(
                authenticated=True,
                is_locked=False,
                failed_attempts=state.failed_attempts,
            )

        state.failed_attempts += 1
        if state.failed_attempts >= MAX_FAILED_ATTEMPTS:
            state.is_locked = True

        return AuthenticationResult(
            authenticated=False,
            is_locked=state.is_locked,
            failed_attempts=state.failed_attempts,
        )
