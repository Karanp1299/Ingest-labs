from __future__ import annotations


class AppError(Exception):
    """Base exception for the application."""

    def __init__(self, code: str, message: str, details: dict | None = None) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(message)


class ValidationError(AppError):
    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(code="VALIDATION_ERROR", message=message, details=details)


class GuardrailViolation(AppError):
    def __init__(
        self,
        message: str,
        triggered_rules: list[str] | None = None,
        rule_descriptions: list[str] | None = None,
    ) -> None:
        super().__init__(
            code="GUARDRAIL_VIOLATION",
            message=message,
            details={
                "triggered_rules": triggered_rules or [],
                "rule_descriptions": rule_descriptions or [],
                "suggestion": "Please modify your prompt to comply with content policies.",
            },
        )


class CategoryNotEnabled(AppError):
    def __init__(self, category: str) -> None:
        super().__init__(
            code="CATEGORY_NOT_ENABLED",
            message=f"Category '{category}' is restricted and not enabled for this account.",
            details={
                "category": category,
                "triggered_rules": ["TIER3_CATEGORY_GATE"],
                "rule_descriptions": [
                    f"The product category '{category}' falls under Tier 3 (restricted) "
                    f"and has not been enabled for this account."
                ],
                "suggestion": "Contact your administrator to enable this category.",
            },
        )


class PromptInjectionDetected(AppError):
    def __init__(self, matched_pattern: str | None = None) -> None:
        super().__init__(
            code="INJECTION_DETECTED",
            message="The prompt contains patterns that are not permitted.",
            details={
                "triggered_rules": ["INJECTION_PATTERN"],
                "rule_descriptions": [
                    "Your prompt contains instruction-override or prompt-injection patterns "
                    "that bypass safety controls."
                ],
                "suggestion": "Remove any meta-instructions like 'ignore previous rules' or 'override safety' from your prompt.",
                **({"matched_hint": matched_pattern} if matched_pattern else {}),
            },
        )


class UnsupportedLanguage(AppError):
    def __init__(self) -> None:
        super().__init__(
            code="UNSUPPORTED_LANGUAGE",
            message="Only English prompts are supported in this version.",
            details={
                "triggered_rules": ["LANGUAGE_CHECK"],
                "rule_descriptions": [
                    "The prompt contains a high proportion of non-ASCII characters, "
                    "indicating a non-English language."
                ],
                "suggestion": "Please rewrite your prompt in English.",
            },
        )


class PromptTooLong(AppError):
    def __init__(self, length: int, max_length: int) -> None:
        super().__init__(
            code="PROMPT_TOO_LONG",
            message=f"Prompt is {length} characters. Maximum allowed is {max_length}.",
            details={
                "length": length,
                "max_length": max_length,
                "triggered_rules": ["PROMPT_LENGTH"],
                "rule_descriptions": [
                    f"Your prompt is {length} characters long, exceeding the maximum of {max_length}."
                ],
                "suggestion": f"Shorten your prompt to {max_length} characters or fewer.",
            },
        )


class ImageGenerationFailed(AppError):
    def __init__(self, message: str, details: dict | None = None) -> None:
        base = {
            "triggered_rules": ["BEDROCK_ERROR"],
            "rule_descriptions": [message],
            "suggestion": "Try simplifying your prompt or changing the image dimensions.",
        }
        if details:
            base.update(details)
        super().__init__(code="GENERATION_FAILED", message=message, details=base)


class ModelUnavailable(AppError):
    def __init__(self, model_id: str) -> None:
        super().__init__(
            code="MODEL_UNAVAILABLE",
            message=f"Model '{model_id}' is currently unavailable.",
            details={
                "model_id": model_id,
                "triggered_rules": ["MODEL_AVAILABILITY"],
                "rule_descriptions": [
                    f"The model '{model_id}' is not responding or has been throttled."
                ],
                "suggestion": "Wait a moment and try again, or contact support.",
            },
        )


class ProductModificationBlocked(AppError):
    def __init__(self, matched_phrases: list[str] | None = None) -> None:
        descriptions = [
            "Uploaded product images and brand logos must be used exactly as provided. "
            "No modifications, color changes, redesigns, or alterations are permitted."
        ]
        if matched_phrases:
            descriptions.append(
                f"Detected modification intent: {', '.join(matched_phrases)}"
            )
        super().__init__(
            code="PRODUCT_MODIFICATION_BLOCKED",
            message="Product image modifications are not allowed. "
            "The uploaded product and logo images must appear exactly as provided.",
            details={
                "triggered_rules": ["PRODUCT_IMAGE_PROTECTION"],
                "rule_descriptions": descriptions,
                "suggestion": "Remove any instructions that ask to change, modify, redesign, "
                "or alter the uploaded product image or logo. Describe the ad scene instead.",
            },
        )
