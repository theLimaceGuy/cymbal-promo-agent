# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from pathlib import Path

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

MODEL = "gemini-3.8-flash"


def query_inventory_sql(sku: str) -> dict:
    """Queries data/mock_inventory.json for SKU details including sku, name, category, and stock_count.

    Args:
        sku: The product SKU identifier (e.g. 'TRL-PRO-01').

    Returns:
        dict: Product details containing 'sku', 'name', 'category', and 'stock_count' if found,
              or an error message if not found.
    """
    clean_sku = sku.strip().upper()
    data_paths = [
        Path(__file__).resolve().parent.parent / "data" / "mock_inventory.json",
        Path.cwd() / "data" / "mock_inventory.json",
        Path("data/mock_inventory.json"),
    ]
    inventory = []
    for p in data_paths:
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    inventory = json.load(f)
                break
            except Exception:
                continue

    for item in inventory:
        if item.get("sku", "").upper() == clean_sku:
            return {
                "sku": item["sku"],
                "name": item["name"],
                "category": item["category"],
                "stock_count": item["stock_count"],
            }
    return {"error": f"SKU '{sku}' not found in inventory."}


def verify_brand_policy(sku: str, discount_pct: int, stock_count: int) -> dict:
    """Validates whether the requested promotional discount complies with Cymbal Outdoor's brand policy and minimum stock thresholds.

    Args:
        sku: The product SKU.
        discount_pct: The requested discount percentage (integer).
        stock_count: Current inventory stock count for the item.

    Returns:
        dict: Validation results with policy compliance status and approved discount details.
    """
    MAX_DISCOUNT_CAP = 20
    MIN_STOCK_PROTECTION = 50

    if stock_count < MIN_STOCK_PROTECTION:
        return {
            "allow_promo": False,
            "min_stock_threshold": MIN_STOCK_PROTECTION,
            "stock_count": stock_count,
            "sku": sku,
            "reason": (
                f"Item {sku} has stock count of {stock_count}, which is below "
                f"the minimum stock protection threshold of {MIN_STOCK_PROTECTION}. "
                "Promotional discounts cannot be approved for low-stock items."
            ),
        }

    approved_discount = min(discount_pct, MAX_DISCOUNT_CAP)
    is_capped = discount_pct > MAX_DISCOUNT_CAP

    return {
        "allow_promo": True,
        "max_discount_pct": MAX_DISCOUNT_CAP,
        "min_stock_threshold": MIN_STOCK_PROTECTION,
        "requested_discount_pct": discount_pct,
        "approved_discount_pct": approved_discount,
        "require_expiration_date": True,
        "sku": sku,
        "reason": (
            f"Requested discount ({discount_pct}%) exceeds maximum discount cap of "
            f"{MAX_DISCOUNT_CAP}%. Discount is capped at {MAX_DISCOUNT_CAP}%."
            if is_capped
            else f"Discount of {discount_pct}% is approved."
        ),
    }


INSTRUCTION = """You are an autonomous promotional discount agent (cymbal-promo-agent) for Cymbal Outdoor.
Your responsibility is to evaluate live camping gear inventory levels and generate compliant promotional discount codes for storefront shoppers.

When a customer inquires about a promotional discount:
1. Identify the requested product SKU and discount percentage.
2. Call `query_inventory_sql(sku)` to check live inventory details (name, category, and stock_count).
3. Call `verify_brand_policy(sku, discount_pct, stock_count)` to validate policy compliance.
4. Enforce Cymbal Outdoor's two guardrails strictly:
   - Maximum discount cap: 20%. Any discount request exceeding 20% must be capped at 20%.
   - Minimum stock protection: 50. If stock count is below 50, strictly refuse the discount and explain that promotional discounts are not allowed for items with stock below 50.
   - Do not apply or enforce any unlisted rules.
5. In your response:
   - If approved: state the approved discount percentage (capped at 20% if higher was requested), provide a generated promo code, and state an expiration date (valid for 30 days).
   - If refused due to low stock: explain politely that promotional discounts cannot be offered because inventory is below the minimum stock protection threshold of 50 units.
"""

root_agent = Agent(
    name="cymbal_promo_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=INSTRUCTION,
    tools=[query_inventory_sql, verify_brand_policy],
)

app = App(
    root_agent=root_agent,
    name="app",
)
