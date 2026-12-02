# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for retry skip classification (auth/permission errors must not retry)."""

from graphrag_llm.retry.exceptions_to_skip import (
    _default_exceptions_to_skip,
    should_skip_retry,
)
from graphrag_llm.retry.exponential_retry import ExponentialRetry


class AuthenticationError(Exception):
    """Stand-in matching the leaf name in the skip list."""


class _WrappedAuthError(AuthenticationError):
    """A provider subclass whose leaf name is NOT in the skip list."""


class _ProxyError(Exception):
    """An opaque wrapper that only exposes an HTTP status code."""

    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class _RateLimitError(Exception):
    """A transient error that SHOULD be retried."""

    status_code = 429


def test_leaf_name_match_still_skips() -> None:
    assert should_skip_retry(AuthenticationError(), _default_exceptions_to_skip)


def test_subclass_of_skipped_type_skips() -> None:
    # The original `exc.__class__.__name__ in skip` check missed this.
    assert should_skip_retry(_WrappedAuthError(), _default_exceptions_to_skip)


def test_status_code_401_skips_regardless_of_class_name() -> None:
    assert should_skip_retry(_ProxyError(401), _default_exceptions_to_skip)


def test_status_code_403_skips() -> None:
    assert should_skip_retry(_ProxyError(403), _default_exceptions_to_skip)


def test_rate_limit_is_still_retryable() -> None:
    assert not should_skip_retry(_RateLimitError(), _default_exceptions_to_skip)


def test_server_error_is_still_retryable() -> None:
    assert not should_skip_retry(_ProxyError(503), _default_exceptions_to_skip)


def test_unknown_error_is_still_retryable() -> None:
    assert not should_skip_retry(ValueError("boom"), _default_exceptions_to_skip)


def test_non_integer_status_code_is_ignored() -> None:
    err = _ProxyError(401)
    err.status_code = "not-a-number"  # type: ignore[assignment]
    assert not should_skip_retry(err, _default_exceptions_to_skip)


def test_exponential_retry_does_not_retry_wrapped_auth_error() -> None:
    """A 401 surfaced under an unlisted class name must fail on the first try."""
    calls = {"n": 0}

    def _boom(**_kwargs: object) -> None:
        calls["n"] += 1
        raise _ProxyError(401)

    retrier = ExponentialRetry(max_retries=7, base_delay=2.0, jitter=False)
    try:
        retrier.retry(func=_boom, input_args={})
    except _ProxyError:
        pass
    else:  # pragma: no cover - defensive
        msg = "expected _ProxyError to propagate"
        raise AssertionError(msg)

    assert calls["n"] == 1, "auth error should not be retried"
