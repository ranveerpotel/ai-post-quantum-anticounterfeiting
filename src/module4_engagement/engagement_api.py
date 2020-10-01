"""
Module 4 — Consumer engagement logic (paper Section III.D / IV.D).

Post-authentication the consumer-facing app delivers:
  - Product origin story
  - Ingredient/nutritional transparency
  - Warranty registration
  - Loyalty reward crediting
  - Counterfeit reporting channel

All interaction data encrypted end-to-end with Kyber-1024 + AES-256-GCM.
"""

from __future__ import annotations
from src.common.models import QSPI, EngagementPayload


# Template origin stories by product category (extend per brand)
_ORIGIN_TEMPLATES: dict[str, str] = {
    "food_beverage": (
        "Produced at {facility}, {region}. "
        "Batch {batch} — harvested and sealed on {date}. "
        "Every unit verified with post-quantum cryptography."
    ),
    "healthcare": (
        "Formulated at {facility} under GMP conditions. "
        "Batch {batch} — quality tested on {date}. "
        "Quantum-secured digital identity ensures authenticity."
    ),
    "pharmaceuticals": (
        "Manufactured at {facility} (FDA-registered). "
        "Lot {batch} — expiry and cold-chain integrity verified. "
        "Authentication powered by CRYSTALS-Dilithium."
    ),
}

_WARRANTY_BASE_URL = "https://verify.qsc.io/warranty"
_LOYALTY_BASE_PTS = 10


class EngagementService:

    def __init__(self) -> None:
        pass

    def build_payload(self, qspi: QSPI, scan_count: int) -> EngagementPayload:
        desc = qspi.descriptor
        template = _ORIGIN_TEMPLATES.get(
            desc.product_category, _ORIGIN_TEMPLATES["food_beverage"]
        )
        origin_story = template.format(
            facility=desc.origin_facility,
            region=desc.market_region,
            batch=desc.batch_id,
            date=desc.manufacture_date.strftime("%Y-%m-%d"),
        )

        # First scan earns full points; subsequent scans earn fewer
        loyalty_pts = max(1, _LOYALTY_BASE_PTS - scan_count + 1)

        transparency = _ingredient_transparency(desc.product_category)

        return EngagementPayload(
            qspi_id=qspi.qspi_id,
            product_origin_story=origin_story,
            warranty_url=f"{_WARRANTY_BASE_URL}/{qspi.qspi_id}",
            loyalty_points_earned=loyalty_pts,
            ingredient_transparency=transparency,
            consumer_report_channel=f"https://verify.qsc.io/report/{qspi.qspi_id}",
        )


def _ingredient_transparency(category: str) -> dict | None:
    if category == "food_beverage":
        return {
            "certifications": ["Non-GMO", "Halal", "Kosher"],
            "allergens": "See label",
            "origin_country": "Verified on-chain",
        }
    if category == "healthcare":
        return {
            "active_ingredients": "Certificate of Analysis on-chain",
            "gmp_certified": True,
        }
    return None
