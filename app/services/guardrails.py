from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.api.schemas.request import ProductCategory, get_content_tier
from app.core.exceptions import (
    CategoryNotEnabled,
    GuardrailViolation,
    ProductModificationBlocked,
    PromptInjectionDetected,
    PromptTooLong,
    UnsupportedLanguage,
)
from app.core.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class GuardrailCheckResult:
    passed: bool
    prompt_filtered: bool = False
    modifications: list[str] = field(default_factory=list)
    content_tier: int = 1
    triggered_rules: list[str] = field(default_factory=list)


class GuardrailService:
    """Pre-generation guardrail engine.

    Loads guardrail data files at init and provides methods to check prompts
    against keyword filters, injection patterns, and tier policies.
    """

    def __init__(self, guardrails_dir: Path, enabled_tier3: list[str], max_prompt_length: int):
        self._max_prompt_length = max_prompt_length
        self._enabled_tier3 = set(enabled_tier3)

        self._blocked_terms: dict[str, list[str]] = self._load_json(
            guardrails_dir / "blocked_terms.json"
        )
        self._soft_flags: dict = self._load_json(guardrails_dir / "soft_flags.json")
        self._injection_patterns: list[re.Pattern] = self._compile_injection_patterns(
            guardrails_dir / "injection_patterns.json"
        )

        all_blocked: list[str] = []
        for category, terms in self._blocked_terms.items():
            if category.startswith("_"):
                continue
            all_blocked.extend(terms)
        self._blocked_set = {t.lower() for t in all_blocked}

        logger.info(
            "guardrails_loaded",
            blocked_terms_count=len(self._blocked_set),
            soft_flag_count=len(self._soft_flags.get("terms", {})),
            injection_patterns_count=len(self._injection_patterns),
            enabled_tier3=list(self._enabled_tier3),
        )

    @staticmethod
    def _load_json(path: Path) -> dict:
        with open(path) as f:
            return json.load(f)

    @staticmethod
    def _compile_injection_patterns(path: Path) -> list[re.Pattern]:
        data = GuardrailService._load_json(path)
        return [re.compile(p, re.IGNORECASE) for p in data.get("patterns", [])]

    def check_prompt_length(self, prompt: str) -> None:
        if len(prompt) > self._max_prompt_length:
            raise PromptTooLong(length=len(prompt), max_length=self._max_prompt_length)

    def check_language(self, prompt: str) -> None:
        """Basic ASCII-range heuristic for English-only enforcement."""
        non_ascii_ratio = sum(1 for c in prompt if ord(c) > 127) / max(len(prompt), 1)
        if non_ascii_ratio > 0.3:
            raise UnsupportedLanguage()

    def check_tier3_enabled(self, category: ProductCategory) -> None:
        tier = get_content_tier(category)
        if tier == 3 and category.value not in self._enabled_tier3:
            raise CategoryNotEnabled(category=category.value)

    def check_injection(self, prompt: str) -> None:
        for pattern in self._injection_patterns:
            if pattern.search(prompt):
                logger.warning("injection_detected", prompt_snippet=prompt[:100])
                raise PromptInjectionDetected()

    def check_blocked_terms(self, prompt: str, category: ProductCategory) -> list[str]:
        """Check prompt against hard-blocked and soft-flagged terms.

        Returns list of triggered rule IDs if hard-blocked.
        """
        prompt_lower = prompt.lower()
        triggered_rules: list[str] = []
        triggered_descriptions: list[str] = []

        for blocked_category, terms in self._blocked_terms.items():
            if blocked_category.startswith("_"):
                continue
            for term in terms:
                if term.lower() in prompt_lower:
                    rule_id = f"G-4-{blocked_category}"
                    triggered_rules.append(rule_id)
                    triggered_descriptions.append(
                        f"Blocked term '{term}' found (category: {blocked_category})"
                    )

        if triggered_rules:
            logger.warning(
                "guardrail_hard_block",
                triggered_rules=triggered_rules,
                category=category.value,
            )
            raise GuardrailViolation(
                message="Your prompt was rejected because it violates content policy.",
                triggered_rules=triggered_rules,
                rule_descriptions=triggered_descriptions,
            )

        return triggered_rules

    def check_soft_flags(self, prompt: str, category: ProductCategory) -> list[str]:
        """Check context-dependent terms. Returns list of flagged terms that were blocked."""
        prompt_lower = prompt.lower()
        blocked_flags: list[str] = []
        soft_terms = self._soft_flags.get("terms", {})

        for term, config in soft_terms.items():
            if term.lower() in prompt_lower:
                allowed_categories = config.get("allowed_categories", [])
                if category.value not in allowed_categories:
                    blocked_flags.append(term)
                    logger.info(
                        "soft_flag_blocked",
                        term=term,
                        category=category.value,
                        reason=config.get("reason", ""),
                    )

        return blocked_flags

    _PRODUCT_MODIFICATION_PATTERNS = [
        re.compile(r"(?i)\b(?:change|modify|alter|edit|update|replace|redesign|transform|recolor|repaint)\s+(?:the\s+)?(?:product|bottle|logo|brand|package|packaging|label|image)\b"),
        re.compile(r"(?i)\b(?:product|bottle|logo|brand|package|label)\s+(?:should be|must be|needs to be)\s+(?:changed|modified|altered|different|redesigned|recolored)\b"),
        re.compile(r"(?i)\b(?:make|turn)\s+(?:the\s+)?(?:product|bottle|logo|brand|package|label)\s+(?:a different|another|new)\b"),
        re.compile(r"(?i)\b(?:different|new|another)\s+(?:color|shape|design|style|look)\s+(?:for|of|on)\s+(?:the\s+)?(?:product|bottle|logo|brand)\b"),
        re.compile(r"(?i)\b(?:remove|delete|erase|hide)\s+(?:the\s+)?(?:product|bottle|logo|brand|label)\b"),
    ]

    def check_product_modification(self, prompt: str, has_reference_images: bool) -> None:
        if not has_reference_images:
            return
        prompt_lower = prompt.lower()
        matched: list[str] = []
        for pattern in self._PRODUCT_MODIFICATION_PATTERNS:
            match = pattern.search(prompt_lower)
            if match:
                matched.append(match.group(0).strip())
        if matched:
            logger.warning("product_modification_blocked", matched=matched)
            raise ProductModificationBlocked(matched_phrases=matched)

    def check_brand_negatives(
        self, prompt: str, negative_keywords: list[str] | None
    ) -> list[str]:
        """Check prompt against brand-specific negative keywords."""
        if not negative_keywords:
            return []

        prompt_lower = prompt.lower()
        violations: list[str] = []
        for keyword in negative_keywords:
            if keyword.lower() in prompt_lower:
                violations.append(keyword)

        return violations

    def run_all_checks(
        self,
        prompt: str,
        category: ProductCategory,
        brand_negative_keywords: list[str] | None = None,
        has_reference_images: bool = False,
    ) -> GuardrailCheckResult:
        """Run the full pre-generation guardrail pipeline.

        Raises on hard failures (tier 4, injection, tier 3 not enabled).
        Returns a result with soft-flag info for the prompt engine to handle.
        """
        content_tier = get_content_tier(category)
        modifications: list[str] = []
        prompt_filtered = False

        self.check_prompt_length(prompt)
        self.check_language(prompt)
        self.check_injection(prompt)
        self.check_tier3_enabled(category)
        self.check_blocked_terms(prompt, category)
        self.check_product_modification(prompt, has_reference_images)

        soft_blocked = self.check_soft_flags(prompt, category)
        if soft_blocked:
            prompt_filtered = True
            modifications.append(f"soft_flags_detected: {', '.join(soft_blocked)}")

        brand_violations = self.check_brand_negatives(prompt, brand_negative_keywords)
        if brand_violations:
            raise GuardrailViolation(
                message="Your prompt contains brand-restricted terms.",
                triggered_rules=["BRAND_NEGATIVE"],
                rule_descriptions=[
                    f"Brand-restricted term '{kw}' found in prompt" for kw in brand_violations
                ],
            )

        logger.info(
            "guardrail_check_passed",
            category=category.value,
            content_tier=content_tier,
            prompt_filtered=prompt_filtered,
        )

        return GuardrailCheckResult(
            passed=True,
            prompt_filtered=prompt_filtered,
            modifications=modifications,
            content_tier=content_tier,
        )
