"""Exception hierarchy for the collection layer."""


class TrendsClientError(Exception):
    """Base exception for collection failures."""


class MissingApiKeyError(TrendsClientError):
    """Raised before network activity when no Trends MCP API key is configured."""


class QuotaExceededError(TrendsClientError):
    """Raised before network activity when the request budget is exhausted."""


class RateLimitHaltError(TrendsClientError):
    """Raised after HTTP 429 and for all later calls on the same client."""


class InvalidResponseError(TrendsClientError):
    """Raised when an API or cache payload does not match expected schemas."""
