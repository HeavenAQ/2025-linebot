from pathlib import Path
import json

import numpy as np
import pytest

from badminton_analysis.ml.smash.checkpoints import (
    SCORING_METHOD,
    CurrentSmashCalibration,
    score_sideways_source,
)
from badminton_analysis.ml.smash.coaching import build_checkpoint_evidence, CRITERIA
from badminton_analysis.ml.smash.scorer import canonical_source


CALIBRATION = CurrentSmashCalibration.load(
    Path(__file__).parents[1]
    / "models/error_isolated_motion/smash/checkpoint_scorer_v1/calibration.json"
)


def motion(shoulder=60, stance=90, hip=0, width=1):
    progress = np.clip((np.arange(40) - 5) / 20, 0, 1)
    p = np.zeros((40, 17, 2))
    for pair, angle, center, span in (
        ((5, 6), -shoulder * progress, (0, 0), width),
        ((11, 12), -hip * progress, (0, 1), 1),
    ):
        theta = np.deg2rad(angle)
        axis = np.column_stack((np.cos(theta), np.sin(theta))) * span / 2
        p[:, pair[0]] = center - axis
        p[:, pair[1]] = center + axis
    theta = np.deg2rad(30 + stance * progress)
    p[:, 16] = p[:, 12] + [0, 2]
    p[:, 15] = p[:, 16] + np.column_stack((np.sin(theta), -np.cos(theta)))
    return p, np.ones(p.shape[:2])


def grade(p, c, **overrides):
    args = dict(
        poses=p,
        confidence=c,
        frames=np.arange(100, 140),
        start=102,
        end=132,
        contact=137,
        full=CALIBRATION.rotation_full,
        previous=17,
    )
    args.update(overrides)
    return score_sideways_source(**args)


def test_simultaneous_mean_base_has_no_previous_score_floor():
    p, c = motion(shoulder=0, stance=0)
    result = grade(p, c)
    assert result["base"]["available"]
    assert result["points"] == 0
    assert result["base_points"] == 0
    assert result["fallback"] is None


def test_upper_bound_reduces_only_earned_sideways_points():
    p, c = motion()
    result = grade(p, c)
    assert result["base_points"] == 20
    assert result["upper"]["status"] == "deducted"
    assert result["upper"]["checks"] == 6
    assert result["upper"]["ratio"] == pytest.approx(1.5)
    assert result["points"] == pytest.approx(20 / 1.5)
    assert result["penalty"] == pytest.approx(20 - 20 / 1.5)
    assert 102 <= result["base"]["event_start"] <= result["base"]["event_end"] <= 132
    assert 102 <= result["upper"]["peak_frame"] <= 132
    assert result["version"] == SCORING_METHOD
    json.dumps(result, allow_nan=False)


def test_reflected_left_hander_uses_same_physical_turn_and_source_clock():
    p, c = motion()
    right = grade(p, c)
    left_anatomical, left_conf = canonical_source(p * [-1, 1], c, "left")
    left, left_conf = canonical_source(left_anatomical, left_conf, "left")
    result = grade(left, left_conf, mirrored=True)
    assert result["points"] == pytest.approx(right["points"])
    assert result["upper"]["ratio"] == pytest.approx(right["upper"]["ratio"])
    assert result["upper"]["peak_frame"] == right["upper"]["peak_frame"]


def test_missing_stance_still_uses_supported_shoulder_and_relative_mean():
    p, c = motion(shoulder=10, stance=0)
    c[:, 16] = 0
    result = grade(p, c)
    assert result["base"]["available"]
    expected = (
        np.mean([10 / CALIBRATION.rotation_full[1], 10 / CALIBRATION.rotation_full[2]])
        * 20
    )
    assert result["base_points"] == pytest.approx(expected)
    assert "stance" in result["base"]["missing"]


@pytest.mark.parametrize(
    "missing", ["shoulder", "support", "clock", "coverage", "short"]
)
def test_unassessable_base_preserves_previously_awarded_points(missing):
    p, c = motion()
    options = {}
    if missing == "shoulder":
        c[:, 5] = 0
    elif missing == "support":
        c[:, [11, 16]] = 0
    elif missing == "clock":
        options["clock_verified"] = False
    elif missing == "coverage":
        options["start"] = 98
    else:
        options["end"] = 105
    result = grade(p, c, **options)
    assert not result["base"]["available"]
    assert result["points"] == 17
    assert result["penalty"] == 0
    assert result["upper"]["status"] == "unassessed"
    assert result["fallback"] == "previous_awarded_points"


def test_incomplete_boundary_tracking_holds_an_apparent_exceedance():
    p, c = motion()
    result = grade(p[2:33], c[2:33], frames=np.arange(102, 133))
    assert result["base"]["available"]
    assert result["upper"]["nominal_ratio"] > 1
    assert result["upper"]["status"] == "timing"
    assert result["upper"]["reason"] == "boundary_tracking"
    assert result["points"] == result["base_points"] == 20


def test_end_on_shoulders_hold_the_upper_penalty():
    p, c = motion(width=0.15)
    result = grade(p, c)
    assert result["base"]["available"]
    assert result["upper"]["nominal_ratio"] > 1
    assert result["upper"]["status"] == "timing"
    assert result["upper"]["reason"] == "foreshortening"
    assert result["points"] == result["base_points"]


def test_large_stance_without_simultaneous_shoulder_excess_is_not_penalized():
    p, c = motion(shoulder=39, stance=110, hip=39)
    result = grade(p, c)
    assert result["upper"]["peaks"]["stance"] > 60
    assert result["upper"]["status"] == "within"
    assert result["points"] == result["base_points"]


def test_shifted_windows_that_remove_the_exceedance_hold_original_credit():
    p, c = motion()
    progress = np.arange(40) / 39
    theta = np.deg2rad(-55.8 * progress)
    axis = np.column_stack((np.cos(theta), np.sin(theta))) / 2
    p[:, 5], p[:, 6] = -axis, axis
    result = grade(p, c)
    assert result["upper"]["nominal_ratio"] > 1
    assert result["upper"]["status"] == "timing"
    assert result["upper"]["reason"] == "boundary"
    assert result["points"] == result["base_points"]


def test_scoring_evidence_reaches_coach_with_exact_source_frames():
    p, c = motion()
    scoring = grade(p, c)
    intervals = {key: dict(start=102, end=132, anchor=115) for key in CRITERIA}
    evidence = build_checkpoint_evidence(
        intervals=intervals,
        window_start=100,
        window_end=139,
        initial_frame=102,
        balance_anchor=132,
        selected_endpoint=139,
        balance_measurement={"available": False},
        sideways_measurement=scoring,
    )
    body = evidence["body_rotation"]
    assert body["sideways_scoring"] == scoring
    assert body["source_interval"] == [102, 132]
    required = {
        *range(scoring["base"]["event_start"], scoring["base"]["event_end"] + 1),
        scoring["upper"]["peak_frame"] - 1,
        scoring["upper"]["peak_frame"],
        scoring["upper"]["peak_frame"] + 1,
    }
    assert required.issubset(body["source_frame_indices"])
    assert body["output_frame_indices"] == [
        frame - 100 for frame in body["source_frame_indices"]
    ]
    json.dumps(evidence, allow_nan=False)


def test_separate_large_shoulder_and_stance_peaks_do_not_form_an_exceedance():
    p, c = motion()
    index = np.arange(40)
    shoulder = 60 * np.maximum(0, 1 - np.abs(index - 12) / 6)
    stance = 90 * np.clip((index - 22) / 8, 0, 1)
    theta = np.deg2rad(-shoulder)
    axis = np.column_stack((np.cos(theta), np.sin(theta))) / 2
    p[:, 5], p[:, 6] = -axis, axis
    p[:, 11], p[:, 12] = [0, 1] - axis, [0, 1] + axis
    theta = np.deg2rad(30 + stance)
    p[:, 16] = p[:, 12] + [0, 2]
    p[:, 15] = p[:, 16] + np.column_stack((np.sin(theta), -np.cos(theta)))
    result = grade(p, c)
    assert result["upper"]["peaks"]["shoulder"] > 40
    assert result["upper"]["peaks"]["stance"] > 60
    assert result["upper"]["status"] == "within"
    assert result["upper"]["ratio"] == pytest.approx(0)
    assert result["points"] == result["base_points"]
