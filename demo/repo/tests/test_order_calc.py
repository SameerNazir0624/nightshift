"""Scenario 1: Code regression tests for order_calc."""

import pytest

from order_calc import apply_discount, calculate_subtotal


def test_calculate_subtotal():
    assert calculate_subtotal([100, 250, 50]) == 400


def test_calculate_subtotal_rejects_negative():
    with pytest.raises(ValueError):
        calculate_subtotal([100, -1])


def test_zero_discount():
    assert apply_discount(1000, 0) == 1000


def test_percentage_discount():
    assert apply_discount(1000, 20) == 800


def test_full_discount():
    assert apply_discount(500, 100) == 0
