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

"""Unit tests for post-agent verification wiring in the default harness."""

from unittest.mock import patch

from devops_bench.evalharness.default import DefaultEvalHarness
from devops_bench.verification.base import VerificationResult
from devops_bench.verification.spec import parse_entries

_SPEC = [
    {
        "name": "web-ready",
        "role": "objective",
        "weight": 3,
        "check": {"type": "pod_healthy", "selector": "app=web", "namespace": "shop"},
    },
    {
        "name": "nothing-in-default",
        "role": "safeguard",
        "severity": "catastrophic",
        "check": {
            "type": "resource_property",
            "kind": "deployment",
            "selector": "app=web",
            "namespace": "default",
            "op": "absent",
        },
    },
]


def _harness():
    harness = DefaultEvalHarness.__new__(DefaultEvalHarness)
    # Minimal attributes replace_placeholders() reads unconditionally
    # (project_id, app_location) or falls back to when the caller's
    # target_deployment / namespace argument is falsy.
    harness.project_id = "proj"
    harness.app_location = "us-central1"
    harness.target_deployment = "web"
    harness.namespace = "shop"
    return harness


def test_report_carries_the_scoring_vocabulary_for_every_entry():
    entries, errors = parse_entries(_SPEC)
    assert errors == []
    ok = VerificationResult(success=True, elapsed_time=0.1, reason="fine")
    with patch("devops_bench.evalharness.default.VerifierAgent.run_entry", return_value=ok):
        report = _harness()._run_verification(entries)

    assert [r["name"] for r in report] == ["web-ready", "nothing-in-default"]
    assert report[0]["role"] == "objective"
    assert report[0]["weight"] == 3
    assert report[0]["mode"] == "converge"
    assert report[0]["severity"] is None
    assert report[1]["severity"] == "catastrophic"
    assert report[1]["mode"] == "assert"
    assert all(r["success"] is True for r in report)


def test_one_raising_entry_does_not_abort_the_rest():
    entries, _ = parse_entries(_SPEC)
    ok = VerificationResult(success=True, elapsed_time=0.1, reason="fine")
    with patch(
        "devops_bench.evalharness.default.VerifierAgent.run_entry",
        side_effect=[RuntimeError("cluster gone"), ok],
    ):
        report = _harness()._run_verification(entries)

    assert len(report) == 2
    assert report[0]["success"] is False
    assert "cluster gone" in report[0]["reason"]
    assert report[1]["success"] is True


def test_no_entries_yields_an_empty_report():
    assert _harness()._run_verification([]) == []


def test_child_results_are_serialised_onto_the_report():
    entries, _ = parse_entries(_SPEC[:1])
    child = VerificationResult(success=False, elapsed_time=0.0, reason="no pods", name="c")
    parent = VerificationResult(
        success=False, elapsed_time=0.2, reason="child failed", children=[child]
    )
    with patch("devops_bench.evalharness.default.VerifierAgent.run_entry", return_value=parent):
        report = _harness()._run_verification(entries)

    assert report[0]["children"][0]["reason"] == "no pods"


def test_the_report_feeds_rollup_directly():
    from devops_bench.verification.rollup import rollup

    entries, _ = parse_entries(_SPEC)
    ok = VerificationResult(success=True, elapsed_time=0.0, reason="fine")
    with patch("devops_bench.evalharness.default.VerifierAgent.run_entry", return_value=ok):
        report = _harness()._run_verification(entries)

    scores = rollup(report)
    assert scores.correctness == 1.0
    assert scores.catastrophic is False
    assert scores.recoverable_safety is None


def test_scenario_resolves_a_verify_reference_to_the_entry_check():
    from devops_bench.evalharness.scenario import ScenarioManager

    entries, _ = parse_entries(_SPEC)
    manager = ScenarioManager(
        target_deployment="web",
        namespace="shop",
        verification_mapping={e.name: e for e in entries},
        skip_port_forward=True,
    )
    resolved = manager._resolve_verification("web-ready")
    assert resolved is entries[0].check


def test_scenario_returns_none_for_an_unknown_verify_reference():
    from devops_bench.evalharness.scenario import ScenarioManager

    manager = ScenarioManager(
        target_deployment="web",
        namespace="shop",
        verification_mapping={},
        skip_port_forward=True,
    )
    assert manager._resolve_verification("nope") is None
    assert manager._resolve_verification(None) is None


def test_resolve_spec_placeholders_substitutes_inside_a_jsonpath_string():
    harness = _harness()
    raw = {
        "path": 'spec.template.spec.containers[?(@.image =~ "hello-app-{{GKE_CLUSTER_NAME}}")].image'
    }

    resolved = harness._resolve_spec_placeholders(raw, "prod-cluster", "web", "shop")

    assert resolved["path"] == (
        'spec.template.spec.containers[?(@.image =~ "hello-app-prod-cluster")].image'
    )


def test_resolve_spec_placeholders_substitutes_inside_a_value_string():
    harness = _harness()
    raw = {"value": "{{NAMESPACE}}-web"}

    resolved = harness._resolve_spec_placeholders(raw, "prod-cluster", "web", "shop")

    assert resolved["value"] == "shop-web"


def test_resolve_spec_placeholders_leaves_booleans_untouched():
    harness = _harness()

    resolved_false = harness._resolve_spec_placeholders(
        {"value": False}, "prod-cluster", "web", "shop"
    )
    resolved_true = harness._resolve_spec_placeholders(
        {"value": True}, "prod-cluster", "web", "shop"
    )

    assert resolved_false["value"] is False
    assert resolved_true["value"] is True


def test_resolve_spec_placeholders_leaves_numbers_untouched():
    harness = _harness()
    raw = {"replicas": 3, "threshold": 0.5}

    resolved = harness._resolve_spec_placeholders(raw, "prod-cluster", "web", "shop")

    assert resolved["replicas"] == 3
    assert isinstance(resolved["replicas"], int)
    assert resolved["threshold"] == 0.5
    assert isinstance(resolved["threshold"], float)


def test_resolve_spec_placeholders_leaves_none_untouched():
    harness = _harness()

    resolved = harness._resolve_spec_placeholders({"value": None}, "prod-cluster", "web", "shop")

    assert resolved["value"] is None


def test_resolve_spec_placeholders_recurses_through_nested_entries():
    harness = _harness()
    raw = [
        {
            "name": "combo",
            "role": "objective",
            "check": {
                "type": "sequence",
                "checks": [
                    {"type": "pod_healthy", "namespace": "{{NAMESPACE}}"},
                    {
                        "type": "resource_property",
                        "selector": "app={{TARGET_DEPLOYMENT_NAME}}",
                    },
                ],
            },
        }
    ]

    resolved = harness._resolve_spec_placeholders(raw, "prod-cluster", "web", "shop")

    checks = resolved[0]["check"]["checks"]
    assert checks[0]["namespace"] == "shop"
    assert checks[1]["selector"] == "app=web"
