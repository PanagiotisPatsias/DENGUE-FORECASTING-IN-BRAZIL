"""Authentication guard with per-account failed-attempt lockout tracking."""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict


class AuthenticationStatus(str, Enum):
    """Possible outcomes of an authentication attempt."""

    SUCCESS = "success"
    INVALID_CREDENTIALS = "invalid_credentials"
    LOCKED = "locked"


@dataclass(frozen=True)
class AuthenticationResult:
    """Result returned by :class:`AuthenticationGuard`."""

    status: AuthenticationStatus

    @property
    def is_authenticated(self) -> bool:
        """Return whether the authentication attempt succeeded."""
        return self.status is AuthenticationStatus.SUCCESS

    @property
    def is_locked(self) -> bool:
        """Return whether the account is locked."""
        return self.status is AuthenticationStatus.LOCKED


class AuthenticationGuard:
    """Apply a five-consecutive-failures lockout policy to credential checks.

    Credential storage and verification remain the responsibility of the
    injected verifier. Lockout state is retained in memory for the lifetime
    of this guard instance.
    """

    MAX_FAILED_ATTEMPTS = 5

    def __init__(self, credential_verifier: Callable[[str, str], bool]):
        """Initialize the guard with a callable that verifies credentials."""
        self._credential_verifier = credential_verifier
        self._failed_attempts: Dict[str, int] = {}
        self._locked_accounts: set[str] = set()

    def authenticate(self, account_id: str, credentials: str) -> AuthenticationResult:
        """Authenticate an account while enforcing the lockout policy.

        Locked accounts are rejected before the credential verifier is called.
        A successful verification clears prior failures for that account. The
        fifth consecutive failed verification locks the account immediately.
        """
        if account_id in self._locked_accounts:
            return AuthenticationResult(AuthenticationStatus.LOCKED)

        if self._credential_verifier(account_id, credentials):
            self._failed_attempts.pop(account_id, None)
            return AuthenticationResult(AuthenticationStatus.SUCCESS)

        failed_attempts = self._failed_attempts.get(account_id, 0) + 1
        self._failed_attempts[account_id] = failed_attempts

        if failed_attempts >= self.MAX_FAILED_ATTEMPTS:
            self._locked_accounts.add(account_id)
            return AuthenticationResult(AuthenticationStatus.LOCKED)

        return AuthenticationResult(AuthenticationStatus.INVALID_CREDENTIALS)
