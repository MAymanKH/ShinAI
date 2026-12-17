import pytest

from shin_ai.providers.gemini_errors import GeminiFailureKind, classify_gemini_error


class APIError(Exception):
    def __init__(self, status_code: int, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (APIError(429, "resource exhausted"), GeminiFailureKind.RATE_LIMIT),
        (APIError(503, "service unavailable"), GeminiFailureKind.TRANSIENT),
        (APIError(401, "invalid key"), GeminiFailureKind.AUTHENTICATION),
        (APIError(400, "bad request"), GeminiFailureKind.INVALID_REQUEST),
        (TimeoutError(), GeminiFailureKind.TIMEOUT),
        (RuntimeError("unknown transport problem"), GeminiFailureKind.UNKNOWN),
    ],
)
def test_classify_gemini_error(error, kind) -> None:
    assert classify_gemini_error(error).kind == kind


def test_classifier_uses_retry_after() -> None:
    failure = classify_gemini_error(APIError(429, "quota", retry_after=17.5))

    assert failure.retry_after_seconds == 17.5


def test_long_error_preserves_structured_retry_delay():
    error = APIError(429, "quota " + "x" * 600 + " {'retryDelay': '8.5s'}")
    failure = classify_gemini_error(error)
    assert failure.retry_after_seconds == 8.5
    assert len(failure.message) <= 500


def test_invalid_key_is_authentication_even_when_returned_as_bad_request():
    error = APIError(400, "API key not valid. Please pass a valid API key. API_KEY_INVALID")
    failure = classify_gemini_error(error)
    assert failure.kind == GeminiFailureKind.AUTHENTICATION
    assert failure.disables_key is True


@pytest.mark.parametrize(
    ("message", "disables"),
    [
        ("API key not valid. Please pass a valid API key.", True),
        ("API key expired. Please renew the API key.", True),
        ("Your API key was reported as leaked.", True),
        ("PERMISSION_DENIED: caller does not have permission for this model", False),
        ("prefix " + "x" * 600 + " API_KEY_INVALID", True),
    ],
)
def test_forbidden_key_disable_markers_use_full_error_message(message: str, disables: bool) -> None:
    failure = classify_gemini_error(APIError(403, message))
    assert failure.kind == GeminiFailureKind.AUTHENTICATION
    assert failure.disables_key is disables
