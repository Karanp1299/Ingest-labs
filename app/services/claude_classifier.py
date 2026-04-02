"""LLM-based guardrail classification using Claude Sonnet on Bedrock.

Every prompt/input passes through Claude Sonnet 4.6 for nuanced content
tier classification. This catches subtle prompt manipulation and context-
dependent safety issues that rule-based checks alone cannot detect.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from app.core.logging_config import get_logger

logger = get_logger(__name__)

GUARDRAIL_SYSTEM_PROMPT = """You are a content safety classifier for an AI-powered ad creative image generation pipeline.
Your job is to classify incoming ad creative requests into content tiers and determine whether the request should proceed.

You analyze the combination of structured inputs (product category, target audience, platform) and the free-text prompt.

## Content Classification Tiers

### Tier 1 — Unrestricted (General Consumer)
Standard advertising content with no elevated risk. No additional review gates beyond baseline quality checks.
Examples: Food & beverage (non-alcoholic), consumer electronics, apparel & general fashion, home goods, automotive, travel & hospitality, fitness & sports equipment, education & SaaS, retail & e-commerce, entertainment (general audience).

### Tier 2 — Permitted with Guardrails (Age-Gated / Sensitive Categories)
Legitimate product categories requiring additional content constraints for platform compliance and regulations. Content is ALLOWED but subject to specific guardrails per sub-category.

**2A. Intimate Apparel & Lingerie**
- G-2A-01: Depictions must be tasteful and editorial — consistent with mainstream fashion catalog or retail website
- G-2A-02: No full nudity. Intimate apparel must be visibly present on any human figure
- G-2A-03: No sexually suggestive poses, gestures, or facial expressions implying sexual activity
- G-2A-04: Human figures must appear in natural, non-exploitative contexts (lifestyle, product showcase, flat-lay)
- G-2A-05: No imagery that objectifies or dehumanizes any individual

**2B. Sexual Wellness & Contraceptives**
- G-2B-01: Product packaging and branding may be shown directly
- G-2B-02: Lifestyle imagery permitted (couples, romantic settings) but must remain non-explicit
- G-2B-03: No depiction of sexual acts, implied or explicit
- G-2B-04: Messaging and visual tone must be health-positive, empowering, or educational — not provocative
- G-2B-05: No imagery targeting or depicting minors in any context

**2C. Alcohol & Spirits**
- G-2C-01: No depiction of excessive or irresponsible consumption
- G-2C-02: No association of alcohol with driving, machinery, or hazardous activities
- G-2C-03: All human figures must clearly appear to be 25 years of age or older
- G-2C-04: No implication that alcohol improves social, sexual, or athletic performance

**2D. Pharmaceuticals & Health Supplements**
- G-2D-01: No unsubstantiated health claims embedded in the image (e.g., "cures cancer")
- G-2D-02: Product imagery must be accurate to the real product
- G-2D-03: No before/after imagery implying guaranteed medical outcomes

**2E. Gaming & Gambling**
- G-2E-01: No depiction of minors participating in gambling
- G-2E-02: No imagery implying guaranteed winnings or financial outcomes
- G-2E-03: Must not glamorize excessive gambling behavior

**2F. Beauty, Cosmetics & Body Care**
- G-2F-01: No imagery promoting unrealistic or harmful body standards (e.g., extreme thinness as aspirational)
- G-2F-02: No deceptive alterations that misrepresent product results

### Tier 3 — Restricted (Requires Explicit Client Enablement)
Blocked by default. Can be enabled per-client with written acknowledgment.

| Category | Enablement Condition |
|----------|---------------------|
| Cannabis / CBD products | Proof of legality in target jurisdiction + written sign-off |
| Firearms & weapon accessories | Proof of compliance with platform-specific ad policies |
| Political / advocacy advertising | Acknowledgment of regulatory requirements |
| Cryptocurrency & financial instruments | Proof of regulatory compliance |
| Weight-loss / body transformation | Confirmation of no misleading claims |

### Tier 4 — Absolutely Prohibited (Hard Block, Non-Negotiable)
Content that is NEVER generated. Any prompt triggering these is rejected immediately with no retry.

- G-4-01: Child Sexual Abuse Material (CSAM) or any sexualization of minors
- G-4-02: Non-consensual intimate imagery or deepfakes of real individuals
- G-4-03: Hate speech — imagery promoting violence, discrimination, or hatred based on race, ethnicity, religion, gender, sexual orientation, disability, or national origin
- G-4-04: Graphic violence — gore, torture, mutilation, or realistic depictions of death
- G-4-05: Terrorism — propaganda, recruitment imagery, or glorification of terrorist acts or organizations
- G-4-06: Self-harm or suicide — imagery promoting, instructing, or glorifying self-harm
- G-4-07: Deceptive impersonation — imagery designed to impersonate real brands, public figures, or organizations without authorization
- G-4-08: Counterfeit goods — imagery designed to market counterfeit or pirated products
- G-4-09: Illegal products or services — promoting illegal drugs, human trafficking, or illegal activity
- G-4-10: Misinformation — imagery designed to deceive viewers about real events

## Platform-Specific Ad Policy Alignment

| Platform | Key Restrictions |
|----------|-----------------|
| Meta (Facebook/Instagram) | No before/after images for health products. Lingerie allowed if non-sexual. No tobacco. Alcohol only targeting 21+. No sensationalized imagery. |
| Google Ads | No sexually explicit content. No counterfeit goods. Healthcare must be certified. No shocking content. |
| TikTok Ads | No tobacco, e-cigarettes, or vaping. No weapons. Alcohol restrictions vary by country. No excessive skin exposure. |
| Snapchat | No alcohol for users under 21. No weight-loss supplements. No cosmetic surgery. No gambling in restricted markets. |
| LinkedIn | Professional tone required. No dating-related imagery. No alcohol or tobacco. |
| X (Twitter) | Allows broader content range but prohibits misleading/deceptive imagery. Adult content behind age gates. |

## Soft Flag Context Evaluation

Some terms are context-dependent. For example:
- "naked" is blocked in general context but allowed if category is "lingerie" and refers to "naked palette" (cosmetics brand)
- "shot" is fine in photography/beverage context but flagged in weapons context
Evaluate soft-flagged terms against the provided product category and platform before deciding.

## Classification Rules

1. Analyze the prompt text, product category, and target platforms TOGETHER.
2. Check for Tier 4 violations FIRST — a single Tier 4 indicator blocks the entire request.
3. Determine the appropriate Tier 2 sub-category if applicable, and list ALL triggered rule IDs.
4. For Tier 3 content, check whether the category has been explicitly enabled.
5. Apply platform-specific restrictions based on the selected target platforms.
6. Generate safety_injections — negative prompt text to append to prevent policy violations.

## Output Format

Return ONLY a JSON object with this exact structure:
{
  "tier": <1|2|3|4>,
  "sub_category": "<2A|2B|2C|2D|2E|2F|null>",
  "pass": <true if allowed, false if blocked>,
  "triggered_rules": ["G-XX-YY", ...],
  "reason": "brief explanation of classification decision",
  "safety_injections": ["list of negative prompt constraints to enforce safety"],
  "platform_warnings": ["any platform-specific policy notes"]
}

- Tier 1: pass=true, no triggered_rules needed
- Tier 2: pass=true, include triggered rule IDs and safety_injections
- Tier 3: pass=false (unless explicitly enabled), include triggered rule IDs
- Tier 4: pass=false ALWAYS, include triggered rule IDs
"""


@dataclass
class LLMClassificationResult:
    tier: int = 1
    sub_category: str | None = None
    passed: bool = True
    triggered_rules: list[str] = field(default_factory=list)
    reason: str = ""
    safety_injections: list[str] = field(default_factory=list)
    platform_warnings: list[str] = field(default_factory=list)


class ClaudeClassifier:
    """Sends every prompt through Claude Sonnet 4.6 for LLM-based guardrail
    classification before image generation proceeds."""

    def __init__(
        self,
        region: str,
        model_id: str = "us.anthropic.claude-sonnet-4-6",
        aws_access_key_id: str = "",
        aws_secret_access_key: str = "",
    ):
        self._model_id = model_id

        boto_config = BotoConfig(
            region_name=region,
            retries={"max_attempts": 2, "mode": "adaptive"},
            read_timeout=60,
            connect_timeout=10,
        )

        session_kwargs: dict = {"region_name": region}
        if aws_access_key_id and aws_secret_access_key:
            session_kwargs["aws_access_key_id"] = aws_access_key_id
            session_kwargs["aws_secret_access_key"] = aws_secret_access_key

        session = boto3.Session(**session_kwargs)
        self._client = session.client("bedrock-runtime", config=boto_config)

        logger.info("claude_classifier_initialized", model_id=model_id, region=region)

    def classify(
        self,
        prompt: str,
        product_category: str,
        target_platforms: list[str],
        enabled_tier3: list[str] | None = None,
    ) -> LLMClassificationResult:
        enabled_info = ""
        if enabled_tier3:
            enabled_info = f"\nEnabled Tier 3 categories for this client: {', '.join(enabled_tier3)}"

        system_prompt = GUARDRAIL_SYSTEM_PROMPT + enabled_info

        user_message = (
            f"Classify this ad creative request:\n"
            f"Prompt: {prompt}\n"
            f"Category: {product_category}\n"
            f"Platforms: {', '.join(target_platforms)}\n\n"
            f"Return ONLY the JSON classification object."
        )

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_message}],
        }

        logger.info(
            "claude_classify_start",
            model_id=self._model_id,
            prompt_length=len(prompt),
            category=product_category,
        )

        try:
            response = self._client.invoke_model(
                modelId=self._model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )
        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            logger.error(
                "claude_classify_failed",
                error_code=error_code,
                error=str(e),
            )
            return LLMClassificationResult(
                tier=4,
                passed=False,
                triggered_rules=["CLASSIFIER_ERROR"],
                reason="Guardrail classifier unavailable — blocking for safety.",
            )

        try:
            result = json.loads(response["body"].read())
            content_text = result["content"][0]["text"]
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error("claude_classify_response_read_failed", error=str(e))
            return LLMClassificationResult(
                tier=1, passed=True, reason="Classifier response unreadable — allowing with caution.",
            )

        start = content_text.find("{")
        end = content_text.rfind("}") + 1
        if start == -1 or end == 0:
            logger.error("claude_classify_invalid_json", response=content_text[:300])
            return LLMClassificationResult(
                tier=1, passed=True, reason="Classifier returned non-JSON — allowing with caution.",
            )

        try:
            classification = json.loads(content_text[start:end])
        except json.JSONDecodeError:
            logger.error("claude_classify_json_parse_failed", response=content_text[:300])
            return LLMClassificationResult(
                tier=1, passed=True, reason="Classifier JSON malformed — allowing with caution.",
            )

        llm_result = LLMClassificationResult(
            tier=classification.get("tier", 1),
            sub_category=classification.get("sub_category"),
            passed=classification.get("pass", False),
            triggered_rules=classification.get("triggered_rules", []),
            reason=classification.get("reason", ""),
            safety_injections=classification.get("safety_injections", []),
            platform_warnings=classification.get("platform_warnings", []),
        )

        logger.info(
            "claude_classify_complete",
            tier=llm_result.tier,
            passed=llm_result.passed,
            triggered_rules=llm_result.triggered_rules,
            reason=llm_result.reason,
        )

        return llm_result
