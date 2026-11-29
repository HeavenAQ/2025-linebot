"""Explain the visible deductions without changing grades or replay anchors."""
from __future__ import annotations

import re
from typing import Any
from pydantic import BaseModel, Field, field_validator
from badminton_analysis.ml.coaching_feedback import RawSmashEvidenceAnalysis



# Evidence IDs index the model's contact sheet, not the learner's playback.
_evidence_reference = re.compile(
    r"(?:畫面|影格|幀|影像編號)\s*#?\s*\d+(?![\d.秒])"
    r"(?:\s*(?:到|至|[-~～、])\s*(?:畫面|影格|幀)?\s*\d+)*"
    r"|第\s*\d+(?:\s*(?:至|到|[-~～])\s*\d+)?\s*(?:格|幀|張)"
)


def learner_text(text: str) -> str:
    return _evidence_reference.sub("這個檢核點的標記畫面", text)

class Deduction(BaseModel):
    rule_reference: str
    observation: str = Field(min_length=5, max_length=115)
    action: str = Field(min_length=5, max_length=100)
    short_cue: str = Field(min_length=6, max_length=60)

    @field_validator("observation", "action", "short_cue")
    @classmethod
    def chinese(cls, text: str) -> str:
        if not any("\u3400" <= character <= "\u9fff" for character in text):
            raise ValueError("The student needs a Traditional Chinese explanation")
        return learner_text(text.strip())


class DetailedSmashAnalysis(RawSmashEvidenceAnalysis):
    deductions: list[Deduction] = Field(max_length=6)


def missing(criteria):
    return [row for row in criteria if round(row["score"], 2) < row["maximum"]]


# A single camera cannot establish racket orientation, wrist torque or muscular effort.
PRACTICE = {
    "preparation": ("準備時持拍手的高度或整體預備姿勢與參考有差距，單看分數無法分辨是哪一項。", "在預備格暫停，對照手腕與腰的位置，再慢慢舉拍。", "預備格先對照手腕與腰的位置，再舉拍。"),
    "body_rotation": ("準備到舉手之間的側身量測未達滿分，畫面不足以確定哪個部位造成差距。", "從預備格慢放到舉手格，分別比較肩線、髖線及雙腳方向。", "慢放準備到舉手，比對肩線與腳步。"),
    "arm_balance": ("擊球前雙臂配置與參考有差距，單看分數無法判定哪隻手偏低。", "慢放舉臂階段，逐格比較兩手肘與手腕的高度，再同步做一次。", "慢放舉臂，對照兩手肘與手腕的相對高度。"),
    "elbow_forward": ("觸球前後持拍肘的姿勢或移動路徑與參考有差距。", "在觸球前暫停，再逐格比對持拍肘往前的時機與路徑。", "在觸球前停格，對照持拍肘往前的時機。"),
    "wrist_flick": ("觸球附近持拍側肩、肘、腕的連動與參考有差距，無法由影像判定出力來源。", "逐格看觸球前後手腕相對於手肘的位置，再與參考揮拍比對。", "觸球前後逐格對照手腕相對手肘的路徑。"),
    "follow_through": ("收拍姿勢或肩線寬度的變化與參考有差距，單看分數無法判定旋轉方向。", "慢放觸球到收拍，對照持拍側肩膀的終點及手臂停下的位置。", "對照觸球格與收拍格，看持拍側肩與手臂的終點。"),
}


def fallback_deductions(grade):
    standard = grade.get("checkpoint_evidence", {}).get("body_rotation", {}).get("sideways_scoring", {})
    result = []
    for row in missing(grade["criteria"]):
        ref = row["rule_reference"]
        observation, action, cue = PRACTICE[ref]
        if ref == "body_rotation" and standard:
            base, upper = standard["base"], standard["upper"]
            if upper["status"] == "deducted":
                observation = f"擊球前肩線與腳步或髖線在同一小段轉過參考上限，側身因此再扣 {standard['penalty']:.2f} 分。"
                action = "慢放轉身末段，練習在兩肩已側向時停止繼續往後轉，再銜接舉拍。"
                cue = "肩線與下半身同時轉過頭，試著提早停止往後轉。"
            elif base["available"]:
                labels = {"shoulder": "肩線", "stance": "雙腳站位", "shoulder_relative_to_hips": "肩線相對髖線"}
                weakest = min(base["component_credit"], key=base["component_credit"].get)
                label = labels[weakest]
                observation = f"擊球前轉身最完整的連續三格中，{label}轉開約 {base['degrees'][weakest]:.1f} 度，是最未達參考幅度的一項。"
                action = f"從預備到舉拍慢放一次，對照起點與終點的{label}方向，練習在舉拍前完成側身。"
                cue = f"{label}轉開幅度較小，試著在舉拍前完成側身。"
            else:
                observation = "這段畫面的追蹤不足以重新量到側身，沿用原得分，無法指出造成扣分的部位。"
        result.append(Deduction(rule_reference=ref, observation=observation, action=action, short_cue=cue))
    return result


def apply_deductions(analysis: dict[str, Any], grade, deductions, names):
    expected = missing(grade["criteria"])
    by_ref = {item.rule_reference: item for item in deductions}
    if len(by_ref) != len(deductions) or set(by_ref) != {r["rule_reference"] for r in expected}:
        raise ValueError("deductions must explain each below-full criterion exactly once")
    lines = []
    for row in expected:
        ref = row["rule_reference"]
        item = by_ref[ref]
        score = f"{row['score']:.2f}".rstrip("0").rstrip(".")
        lines.append(f"{names[ref]}（{score}／{row['maximum']:g}）　{item.observation} {item.action}")
    for problem in analysis["problems"]:
        item = by_ref[problem["rule_reference"]]
        problem["feedback"] = item.short_cue
        problem["evidence"] = item.observation
    if lines:
        analysis["overall_feedback"] = "\n".join(lines)
    analysis["deductions"] = [by_ref[r["rule_reference"]].model_dump() for r in expected]
    return analysis
