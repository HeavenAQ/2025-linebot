import pytest
from api.smash_deductions import apply_deductions, fallback_deductions, learner_text, missing


def test_high_score_still_explains_every_visible_deduction_without_extra_freezes():
    grade = {"criteria": [{"rule_reference": "preparation", "score": 4.9, "maximum": 5},
                          {"rule_reference": "wrist_flick", "score": 30, "maximum": 30}]}
    rows = fallback_deductions(grade)
    assert [r["rule_reference"] for r in missing(grade["criteria"])] == ["preparation"]
    result = apply_deductions({"problems": []}, grade, rows, {"preparation": "預備"})
    assert "4.9／5" in result["overall_feedback"]
    assert "手腕與腰" in result["overall_feedback"]
    assert result["problems"] == []
    with pytest.raises(ValueError): apply_deductions(result, grade, [], {})
    with pytest.raises(ValueError): apply_deductions(result, grade, rows*2, {})


def test_excess_turn_and_unmeasurable_turn_have_different_feedback():
    rule = {"base": {"available": False}, "upper": {"status": "unassessed"}, "penalty": 0.0}
    grade = {"criteria": [{"rule_reference": "body_rotation", "score": 18.63, "maximum": 20}],
             "checkpoint_evidence": {"body_rotation": {"sideways_scoring": rule}}}
    assert "沿用原得分" in fallback_deductions(grade)[0].observation
    rule.update(upper={"status": "deducted"}, penalty=.626)
    row = fallback_deductions(grade)[0]
    assert "再扣 0.63" in row.observation
    assert "停止" in row.action


def test_private_evidence_identifiers_do_not_reach_the_learner():
    assert learner_text("從畫面65到69比較") == "從這個檢核點的標記畫面比較"
    assert learner_text("肩線變化 40 度") == "肩線變化 40 度"
