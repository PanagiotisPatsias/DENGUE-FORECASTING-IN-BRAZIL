"""Authentication lockout state management.

This module keeps lockout state in memory. Callers provide credential validation so
this service can enforce failed-attempt limits without storing credentials.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable


CredentialVerifier = Callable[[str, str], bool]


class AuthenticationStatus(str, Enum):
    """Outcomes returned by an authentication attempt."""

    AUTHENTICATED = "authenticated"
    INVALID_CREDENTIALS = "invalid_credentials"
    LOCKED = "locked"


@dataclass(frozen=True)
class AuthenticationResult:
    """The outcome and current failed-attempt state for an account."""

    status: AuthenticationStatus
    failed_attempts: int


class AuthenticationService:
    """Authenticate accounts while enforcing a consecutive-failure lockout limit."""

    def __init__(self, credential_verifier: CredentialVerifier, threshold: int = 5):
        """Initialize the service with credential verification and a lockout threshold."""
        if threshold < 1:
            raise ValueError("threshold must be at least 1")

        self._credential_verifier = credential_verifier
        self._threshold = threshold
        self._failed_attempts: dict[str, int] = {}
        self._locked_accounts: set[str] = set()

    def authenticate(self, account_identifier: str, credentials: str) -> AuthenticationResult:
        """Authenticate an account, rejecting locked accounts before verification.

        A successful verification clears prior failed attempts. Failed verification
        increments the account's consecutive-failure count and locks the account at
        the configured threshold. Locks persist for the lifetime of this service.
        """
        if self.is_locked(account_identifier):
            return AuthenticationResult(
                status=AuthenticationStatus.LOCKED,
                failed_attempts=self.failed_attempts(account_identifier),
            )

        if self._credential_verifier(account_identifier, credentials):
            self._failed_attempts.pop(account_identifier, None)
            return AuthenticationResult(
                status=AuthenticationStatus.AUTHENTICATED,
                failed_attempts=0,
            )

        attempts = self.failed_attempts(account_identifier) + 1
        self._failed_attempts[account_identifier] = attempts

        if attempts >= self._threshold:
            self._locked_accounts.add(account_identifier)
            return AuthenticationResult(
                status=AuthenticationStatus.LOCKED,
                failed_attempts=attempts,
            )

        return AuthenticationResult(
            status=AuthenticationStatus.INVALID_CREDENTIALS,
            failed_attempts=attempts,
        )

    def failed_attempts(self, account_identifier: str) -> int:
        """Return the account's current consecutive failed-attempt count."""
        return self._failed_attempts.get(account_identifier, 0)

    def is_locked(self, account_identifier: str) -> bool:
        """Return whether the account is locked."""
        return account_identifier in self._locked_accounts
