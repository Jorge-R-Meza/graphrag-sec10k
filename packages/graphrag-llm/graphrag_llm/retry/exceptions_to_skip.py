# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Classification of exceptions that must not be retried."""

_default_exceptions_to_skip = [
    "BadRequestError",
    "UnsupportedParamsError",
    "ContextWindowExceededError",
    "ContentPolicyViolationError",
    "ImageFetchError",
    "InvalidRequestError",
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "UnprocessableEntityError",
    "APIConnectionError",
    "APIError",
    "ServiceUnavailableError",
    "APIResponseValidationError",
    "BudgetExceededError",
]

# HTTP status codes that are never worth retrying: authentication, permission,
# and client-request errors. Retryable statuses (408 timeout, 409 conflict,
# 429 rate-limit, and all 5xx) are intentionally excluded so genuine transient
# failures still back off and retry.
_non_retryable_status_codes = frozenset({400, 401, 403, 404, 422})


def should_skip_retry(
    exc: BaseException,
    exceptions_to_skip: list[str],
) -> bool:
    """Return True when `exc` must not be retried.

    Classifies by two independent signals so a fatal error is caught no matter
    how the provider surfaces it:

    1. Class-name match against `exceptions_to_skip`, walking the full method
       resolution order. The original check only compared the leaf class name
       (`exc.__class__.__name__`), so a *subclass* of a skipped type — or an
       auth error wrapped/re-raised under a different name by a proxy — slipped
       through and was retried up to `max_retries` times with backoff.
    2. HTTP status code. litellm/openai exceptions expose a ``status_code``
       attribute; a 401/403 is fatal regardless of the wrapper class name, so
       an expired token stops the request immediately instead of spraying
       retries across every in-flight chunk.
    """
    skip = set(exceptions_to_skip)
    for klass in type(exc).__mro__:
        if klass.__name__ in skip:
            return True

    status = getattr(exc, "status_code", None)
    if status is not None:
        try:
            if int(status) in _non_retryable_status_codes:
                return True
        except (TypeError, ValueError):
            pass

    return False
