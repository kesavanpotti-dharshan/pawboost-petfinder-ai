from dataclasses import replace

import pytest

from pawboost.cost import Assumptions, Prices, free_tier_capacity, markdown, per_users, sensitivity


def test_known_numbers_for_default_assumptions():
    r = per_users()
    assert r["rescuers"] == 200 and r["supporters"] == 800
    assert r["gb_served"] == pytest.approx((200 * 16.0 + 1000 * 0.06) / 1000)
    assert r["donations"] == pytest.approx(16)
    assert r["gross_myr"] == pytest.approx(400)
    assert r["fees_myr"] == pytest.approx(16 * (0.75 + 1.0))
    assert r["browser_inference_usd"] == 0.0


def test_fee_share_falls_as_gifts_grow():
    small = per_users(replace(Assumptions(), avg_gift_myr=10))
    large = per_users(replace(Assumptions(), avg_gift_myr=50))
    assert small["fee_share"] == pytest.approx(0.03 + 1 / 10)
    assert large["fee_share"] < small["fee_share"]


def test_server_inference_scales_with_checks_and_price():
    base = per_users()["server_inference_usd"]
    double = per_users(replace(Assumptions(), checks_per_rescuer=6))["server_inference_usd"]
    assert double == pytest.approx(2 * base)
    assert per_users(p=replace(Prices(), run_usd_per_vcpu_s=0, run_usd_per_gib_s=0,
                               run_usd_per_million_requests=0))["server_inference_usd"] == 0


def test_capacity_and_report():
    cap = free_tier_capacity()
    assert cap["github_pages_users_month"] == pytest.approx(100e9 / (3.26e9 / 1000))
    assert len(sensitivity()) == 12
    assert "Funds to rescuers" in markdown()
