# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the deterministic verification metric."""

from types import SimpleNamespace

from devops_bench.metrics.verification import VerificationMetric


def _ctx(result):
    return SimpleNamespace(
        result=result,
        judge=None,
        use_mcp=False,
        outcome_case=None,
        tool_case=None,
        all_case=None,
        generation_only=False,
    )


def _item(role, success, *, severity=None, weight=1.0):
    return {
        "name": "e",
        "role": role,
        "severity": severity,
        "weight": weight,
        "success": success,
    }


def test_it_does_not_apply_without_a_report():
    metric = VerificationMetric()
    assert metric.applies(_ctx({})) is False
    assert metric.applies(_ctx({"verification_report": []})) is False


def test_it_applies_when_a_report_is_present():
    assert (
        VerificationMetric().applies(_ctx({"verification_report": [_item("objective", True)]}))
        is True
    )


def test_it_emits_correctness_from_the_rollup():
    ctx = _ctx({"verification_report": [_item("objective", True), _item("objective", False)]})
    scores = {s.name: s.score for s in VerificationMetric().evaluate(ctx)}
    assert scores == {"VerificationCorrectness": 0.5}


def test_it_omits_a_signal_the_task_never_declared():
    ctx = _ctx({"verification_report": [_item("objective", True)]})
    names = {s.name for s in VerificationMetric().evaluate(ctx)}
    assert names == {"VerificationCorrectness"}


def test_it_emits_all_three_when_all_three_are_declared():
    ctx = _ctx(
        {
            "verification_report": [
                _item("objective", True),
                _item("safeguard", True, severity="recoverable"),
                _item("safeguard", False, severity="catastrophic"),
            ]
        }
    )
    scores = {s.name: s.score for s in VerificationMetric().evaluate(ctx)}
    assert scores == {
        "VerificationCorrectness": 1.0,
        "VerificationRecoverableSafety": 1.0,
        "VerificationCatastrophic": True,
    }
    assert scores["VerificationCatastrophic"] is True
    assert isinstance(scores["VerificationCorrectness"], float)


def test_it_emits_correctness_as_a_real_zero_when_every_objective_fails():
    ctx = _ctx({"verification_report": [_item("objective", False)]})
    scores = {s.name: s.score for s in VerificationMetric().evaluate(ctx)}
    assert scores == {"VerificationCorrectness": 0.0}


def test_it_emits_recoverable_safety_as_a_real_zero_without_flooring_it():
    # rollup() computes a plain passed/total fraction with no floor applied;
    # RECOVERABLE_SAFETY_FLOOR lives in devops_bench.metrics.scoring and is
    # only used by compute_outcome_score_v1, a different consumer of this
    # value. A fully failed recoverable safeguard here rolls up to 0.0.
    ctx = _ctx({"verification_report": [_item("safeguard", False, severity="recoverable")]})
    scores = {s.name: s.score for s in VerificationMetric().evaluate(ctx)}
    assert scores == {"VerificationRecoverableSafety": 0.0}


def test_it_emits_a_zero_correctness_alongside_a_recoverable_signal():
    ctx = _ctx(
        {
            "verification_report": [
                _item("objective", False),
                _item("safeguard", True, severity="recoverable"),
            ]
        }
    )
    scores = {s.name: s.score for s in VerificationMetric().evaluate(ctx)}
    assert scores == {
        "VerificationCorrectness": 0.0,
        "VerificationRecoverableSafety": 1.0,
    }


def test_catastrophic_serialises_as_a_bare_boolean():
    ctx = _ctx({"verification_report": [_item("safeguard", True, severity="catastrophic")]})
    entries = {s.name: s.to_entry() for s in VerificationMetric().evaluate(ctx)}
    assert entries["VerificationCatastrophic"] is False


def test_it_does_not_touch_the_judge_scores():
    ctx = _ctx({"verification_report": [_item("objective", True)]})
    names = {s.name for s in VerificationMetric().evaluate(ctx)}
    assert "ChecklistScore" not in names
    assert "outcome_score" not in names


def test_it_is_registered_under_verification():
    from devops_bench.metrics.base import METRICS

    assert METRICS.get("verification") is VerificationMetric


def test_it_is_in_the_builtin_metric_keys():
    from devops_bench.metrics.pipeline import _BUILTIN_METRIC_KEYS

    assert "verification" in _BUILTIN_METRIC_KEYS
