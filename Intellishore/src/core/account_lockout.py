"""In-memory authentication lockout support."""

from collections.abc import Callable
from enum import Enum


MAX_FAILED_ATTEMPTS = 5


class AuthenticationResult(str, Enum):
    """Outcomes returned by :class:`AccountLockoutService`."""

    SUCCESS = "success"
    INVALID_CREDENTIALS = "invalid_credentials"
    LOCKED = "locked"


class AccountLockoutService:
    """Authenticate users while tracking consecutive failed attempts in memory."""

    def __init__(
        self,
        credential_validator: Callable[[str, str], bool],
        max_failed_attempts: int = MAX_FAILED_ATTEMPTS,
    ) -> None:
        """Initialize the service with a caller-provided credential validator."""
        if max_failed_attempts < 1:
            raise ValueError("max_failed_attempts must be at least 1")

        self._credential_validator = credential_validator
        self._max_failed_attempts = max_failed_attempts
        self._failed_attempts: dict[str, int] = {}
        self._locked_users: set[str] = set()

    def authenticate(self, user_id: str, credential: str) -> AuthenticationResult:
        """Authenticate a user, locking the account after consecutive failures.

        Locked users are denied before credential validation is attempted.
        """
        if self.is_locked(user_id):
            return AuthenticationResult.LOCKED

        if self._credential_validator(user_id, credential):
            self._failed_attempts.pop(user_id, None)
            return AuthenticationResult.SUCCESS

        failed_attempts = self._failed_attempts.get(user_id, 0) + 1
        self._failed_attempts[user_id] = failed_attempts
        if failed_attempts >= self._max_failed_attempts:
            self._locked_users.add(user_id)

        return AuthenticationResult.INVALID_CREDENTIALS

    def is_locked(self, user_id: str) -> bool:
        """Return whether the user has been locked due to failed attempts."""
        return user_id in self._locked_users

    def failed_attempts_for(self, user_id: str) -> int:
        """Return the user's current consecutive failed-attempt count."""
        return self._failed_attempts.get(user_id, 0)
