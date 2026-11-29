"""Synthetic order calculation module for NightShift demo."""

from __future__ import annotations


def calculate_subtotal(unit_prices_cents: list[int]) -> int:
    """Return the sum of item prices in cents."""
    if any(p < 0 for p in unit_prices_cents):
        raise ValueError("unit price cannot be negative")
    return sum(unit_prices_cents)


def apply_discount(price_cents: int, discount_pct: int) -> int:
    """Return discounted price in cents (e.g. 1000 with 20% -> 800)."""
    if price_cents < 0:
        raise ValueError("price_cents must be non-negative")
    if not 0 <= discount_pct <= 100:
        raise ValueError("discount_pct must be between 0 and 100")
    return price_cents - discount_pct
