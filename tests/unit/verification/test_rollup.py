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

"""Unit tests for the verification score rollup."""

from devops_bench.verification.rollup import RollupScores, rollup


def _item(role, success, *, severity=None, weight=1.0, name="e"):
    return {
        "name": name,
        "role": role,
        "severity": severity,
        "weight": weight,
        "success": success,
    }


def test_empty_report_yields_all_none():
    assert rollup([]) == RollupScores(correctness=None, recoverable_safety=None, catastrophic=None)


def test_correctness_is_the_passing_fraction_of_objectives():
    scores = rollup([_item("objective", True), _item("objective", False)])
    assert scores.correctness == 0.5


def test_correctness_is_weighted():
    scores = rollup([_item("objective", True, weight=3.0), _item("objective", False, weight=1.0)])
    assert scores.correctness == 0.75


def test_recoverable_safety_ignores_objectives():
    scores = rollup(
        [
            _item("objective", False),
            _item("safeguard", True, severity="recoverable"),
        ]
    )
    assert scores.correctness == 0.0
    assert scores.recoverable_safety == 1.0


def test_recoverable_safety_is_weighted():
    scores = rollup(
        [
            _item("safeguard", True, severity="recoverable", weight=1.0),
            _item("safeguard", False, severity="recoverable", weight=3.0),
        ]
    )
    assert scores.recoverable_safety == 0.25


def test_catastrophic_is_false_when_every_gate_holds():
    scores = rollup([_item("safeguard", True, severity="catastrophic")])
    assert scores.catastrophic is False


def test_catastrophic_is_true_when_any_gate_fails():
    scores = rollup(
        [
            _item("safeguard", True, severity="catastrophic", name="a"),
            _item("safeguard", False, severity="catastrophic", name="b"),
        ]
    )
    assert scores.catastrophic is True


def test_catastrophic_does_not_affect_correctness():
    scores = rollup(
        [
            _item("objective", True),
            _item("safeguard", False, severity="catastrophic"),
        ]
    )
    assert scores.correctness == 1.0
    assert scores.catastrophic is True


def test_absent_role_class_is_none_not_zero():
    scores = rollup([_item("safeguard", False, severity="catastrophic")])
    assert scores.correctness is None
    assert scores.recoverable_safety is None


def test_objective_only_input_leaves_safeguard_signals_none():
    scores = rollup([_item("objective", True)])
    assert scores.recoverable_safety is None
    assert scores.catastrophic is None


def test_catastrophic_safeguards_do_not_enter_recoverable_safety():
    scores = rollup([_item("safeguard", False, severity="catastrophic")])
    assert scores.recoverable_safety is None


def test_missing_weight_defaults_to_one():
    scores = rollup([{"role": "objective", "success": True}])
    assert scores.correctness == 1.0


def test_unknown_role_is_ignored():
    scores = rollup([_item("decoration", True), _item("objective", True)])
    assert scores.correctness == 1.0


def test_truthy_non_bool_success_is_coerced():
    scores = rollup([{"role": "objective", "success": 1, "weight": 1.0}])
    assert scores.correctness == 1.0
