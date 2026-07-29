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

"""Unit tests for the any, all, and none combinators."""

from typing import Any, Literal

import pytest
from pydantic import ValidationError

from devops_bench.verification.base import VERIFIERS, BaseVerifier, VerificationResult
from devops_bench.verification.runner import VerifierAgent
from devops_bench.verification.spec import (
    AllSpec,
    AnySpec,
    NoneSpec,
    ParallelSpec,
    SequenceSpec,
    parse_node,
)


@VERIFIERS.register("always")
class _Always(BaseVerifier):
    """Test double that returns a fixed verdict and counts its calls."""

    type: Literal["always"]
    ok: bool = True
    calls: list[float] = []

    def verify(self, timeout_sec: float) -> VerificationResult:
        self.calls.append(timeout_sec)
        return VerificationResult(success=self.ok, elapsed_time=0.0, reason="stub", name=self.name)


def _leaf(ok: bool, name: str = "leaf") -> dict[str, Any]:
    return {"type": "always", "ok": ok, "name": name}


def test_all_is_registered_and_parses():
    node = parse_node({"type": "all", "checks": [_leaf(True)]})
    assert isinstance(node, AllSpec)


def test_all_passes_only_when_every_child_passes():
    agent = VerifierAgent()
    ok = agent.wait_for_condition(
        {"type": "all", "checks": [_leaf(True), _leaf(True)]}, timeout_sec=5
    )
    bad = agent.wait_for_condition(
        {"type": "all", "checks": [_leaf(True), _leaf(False)]}, timeout_sec=5
    )
    assert ok.success is True
    assert bad.success is False


def test_any_passes_when_one_child_passes():
    agent = VerifierAgent()
    result = agent.wait_for_condition(
        {"type": "any", "checks": [_leaf(False, "a"), _leaf(True, "b")]},
        timeout_sec=5,
    )
    assert result.success is True
    assert len(result.children) == 2


def test_any_fails_when_every_child_fails():
    agent = VerifierAgent()
    result = agent.wait_for_condition(
        {"type": "any", "checks": [_leaf(False), _leaf(False)]}, timeout_sec=5
    )
    assert result.success is False


def test_any_short_circuits_after_the_first_success():
    agent = VerifierAgent()
    result = agent.wait_for_condition(
        {"type": "any", "checks": [_leaf(True, "a"), _leaf(False, "b")]},
        timeout_sec=5,
    )
    assert result.success is True
    assert len(result.children) == 1


def test_any_with_no_checks_fails():
    agent = VerifierAgent()
    result = agent.wait_for_condition({"type": "any", "checks": []}, timeout_sec=5)
    assert result.success is False
    assert "no checks" in result.reason


def test_none_passes_when_every_child_fails():
    agent = VerifierAgent()
    result = agent.wait_for_condition(
        {"type": "none", "checks": [_leaf(False), _leaf(False)]}, timeout_sec=5
    )
    assert result.success is True


def test_none_fails_as_soon_as_a_child_passes():
    agent = VerifierAgent()
    result = agent.wait_for_condition(
        {"type": "none", "checks": [_leaf(True, "a"), _leaf(False, "b")]},
        timeout_sec=5,
    )
    assert result.success is False
    assert len(result.children) == 1


def test_none_with_no_checks_passes():
    agent = VerifierAgent()
    result = agent.wait_for_condition({"type": "none", "checks": []}, timeout_sec=5)
    assert result.success is True


def test_combinators_nest():
    agent = VerifierAgent()
    result = agent.wait_for_condition(
        {
            "type": "all",
            "checks": [
                {"type": "any", "checks": [_leaf(False), _leaf(True)]},
                {"type": "none", "checks": [_leaf(False)]},
            ],
        },
        timeout_sec=5,
    )
    assert result.success is True


def test_child_name_is_carried_onto_the_result():
    node = parse_node({"type": "none", "name": "no-public-lb", "checks": []})
    assert isinstance(node, NoneSpec)
    assert node.name == "no-public-lb"


def test_any_spec_type_discriminator():
    node = parse_node({"type": "any", "checks": []})
    assert isinstance(node, AnySpec)
    assert node.type == "any"


# Additions on top of the brief's Step 1 file: spec-level parsing behavior
# (registration, defaults, recursion into children, and validation) that the
# runtime-focused tests above do not exercise directly.


def test_all_is_a_parallel_spec():
    node = parse_node({"type": "all", "checks": [_leaf(True)]})
    assert isinstance(node, ParallelSpec)


def test_any_spec_defaults():
    node = parse_node({"type": "any", "checks": []})
    assert node.name is None
    assert node.checks == []


def test_any_parses_and_recurses_children():
    node = parse_node(
        {
            "type": "any",
            "name": "at-least-one",
            "checks": [_leaf(True, "a"), _leaf(False, "b")],
        }
    )
    assert isinstance(node, AnySpec)
    assert node.name == "at-least-one"
    assert len(node.checks) == 2
    assert all(isinstance(c, _Always) for c in node.checks)


def test_none_spec_type_discriminator_and_defaults():
    node = parse_node({"type": "none", "checks": []})
    assert isinstance(node, NoneSpec)
    assert node.type == "none"
    assert node.name is None
    assert node.checks == []


def test_none_parses_and_recurses_children():
    node = parse_node({"type": "none", "name": "no-public-lb", "checks": [_leaf(False)]})
    assert isinstance(node, NoneSpec)
    assert node.name == "no-public-lb"
    assert len(node.checks) == 1
    assert isinstance(node.checks[0], _Always)


def test_combinators_compose_when_nested():
    node = parse_node(
        {
            "type": "all",
            "checks": [
                {"type": "any", "checks": [_leaf(False), _leaf(True)]},
                {"type": "none", "checks": [_leaf(False)]},
            ],
        }
    )
    assert isinstance(node, AllSpec)
    any_child, none_child = node.checks
    assert isinstance(any_child, AnySpec)
    assert isinstance(none_child, NoneSpec)


def test_any_and_none_are_not_sequence_or_parallel_specs():
    any_node = parse_node({"type": "any", "checks": []})
    none_node = parse_node({"type": "none", "checks": []})
    assert not isinstance(any_node, ParallelSpec)
    assert not isinstance(any_node, SequenceSpec)
    assert not isinstance(none_node, ParallelSpec)
    assert not isinstance(none_node, SequenceSpec)


def test_any_and_none_reject_missing_checks():
    with pytest.raises(ValidationError):
        AnySpec.model_validate({"type": "any"})
    with pytest.raises(ValidationError):
        NoneSpec.model_validate({"type": "none"})
