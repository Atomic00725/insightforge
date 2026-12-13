from insightforge.evals import grade_entity, grade_insight, grade_number
from insightforge.grounding import check_grounding


def test_number_grading_tolerance_and_scale():
    assert grade_number(28.64, 28.6)
    assert grade_number(28.64, 0.2864)  # fraction instead of percent
    assert not grade_number(28.64, 31.0)
    assert not grade_number(28.64, None)
    assert grade_number(1738983.4, 1738983)


def test_entity_grading():
    assert grade_entity("West", "West")
    assert grade_entity("Delivery Delay", "delivery delay")
    assert grade_entity("2025-12", "December 2025")
    assert grade_entity("2025-12", "Dec 2025")
    assert not grade_entity("2025-12", "November 2025")
    assert not grade_entity("West", None)


def test_insight_grading():
    kw = [["shipping", "delivery"], ["delay", "slow"]]
    assert grade_insight(kw, "Delivery delays after the carrier change")
    assert not grade_insight(kw, "Prices went up")


def test_grounding_flags_invented_numbers():
    text = "Revenue was £1.74M, up 12.3% on 2024. Returns hit 28.6% in July. Margin reached 51.2%."
    rep = check_grounding(text, [1738983.4, 12.31, 0.2864])
    assert rep.checked == 4
    assert rep.grounded == 3
    assert rep.ungrounded == ["51.2%"]


def test_grounding_skips_years_and_small_ints():
    rep = check_grounding("In 2025, 3 regions grew over 12 months.", [])
    assert rep.checked == 0 and rep.score == 1.0
