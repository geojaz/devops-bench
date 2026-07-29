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

"""Unit tests for the resource_property verifier."""

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from devops_bench.verification.spec import parse_node
from devops_bench.verification.verifiers.resource_property import (
    ResourcePropertyVerifier,
    to_number,
)

_GET = "devops_bench.verification.verifiers.resource_property.get_resource"


def _deployment(name="web", ready=2, ns="shop"):
    return {
        "kind": "Deployment",
        "metadata": {"name": name, "namespace": ns},
        "status": {"readyReplicas": ready},
        "spec": {
            "template": {
                "spec": {
                    "containers": [
                        {"name": "sidecar", "image": "proxy:1"},
                        {"name": "web", "image": "web:2"},
                    ]
                }
            }
        },
    }


def _items(*objs):
    return {"apiVersion": "v1", "kind": "List", "items": list(objs)}


def _multi_container_deployment(name="web", ns="shop"):
    """One deployment with three containers: satisfying, violating, and missing.

    ``web`` satisfies a ``cpu >= 100m`` check, ``sidecar`` violates it, and
    ``init`` declares no ``resources`` block at all, so the wildcard path
    resolves to no value for it rather than a failing one.
    """
    return {
        "kind": "Deployment",
        "metadata": {"name": name, "namespace": ns},
        "spec": {
            "template": {
                "spec": {
                    "containers": [
                        {"name": "web", "resources": {"requests": {"cpu": "200m"}}},
                        {"name": "sidecar", "resources": {"requests": {"cpu": "50m"}}},
                        {"name": "init"},
                    ]
                }
            }
        },
    }


_MULTI_CONTAINER_CPU_PATH = "spec.template.spec.containers[*].resources.requests.cpu"


def _verifier(**kwargs):
    base = {"type": "resource_property", "kind": "deployment"}
    base.update(kwargs)
    return ResourcePropertyVerifier(**base)


# -- quantity parsing ---------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2", 2.0),
        ("1.5", 1.5),
        ("150m", 0.15),
        ("192Mi", 192 * 1024 * 1024),
        ("1Gi", 1024**3),
        ("2k", 2000.0),
        ("3M", 3_000_000.0),
        (7, 7.0),
        (7.5, 7.5),
    ],
)
def test_to_number_parses_kubernetes_quantities(text, expected):
    assert to_number(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "abc", None, True, {"a": 1}])
def test_to_number_returns_none_for_non_quantities(text):
    assert to_number(text) is None


def test_quantities_compare_numerically_not_lexically():
    # "192Mi" > "1Gi" lexically but not numerically.
    assert to_number("192Mi") < to_number("1Gi")


# -- schema validation --------------------------------------------------


def test_resource_name_and_selector_are_mutually_exclusive():
    with pytest.raises(ValidationError, match="not both"):
        _verifier(op="exists", resource_name="web", selector="app=web")


def test_comparison_op_requires_a_path():
    with pytest.raises(ValidationError, match="requires 'path'"):
        _verifier(op="gte", value=2)


def test_comparison_op_requires_a_value():
    with pytest.raises(ValidationError, match="requires 'value'"):
        _verifier(op="gte", path="status.readyReplicas")


def test_absent_does_not_take_a_path():
    with pytest.raises(ValidationError, match="does not take 'path'"):
        _verifier(op="absent", path="status.readyReplicas")


def test_exists_without_a_path_does_not_take_a_quantifier():
    with pytest.raises(ValidationError, match="does not take 'quantifier'"):
        _verifier(op="exists", quantifier="none")


def test_absent_does_not_take_a_quantifier():
    with pytest.raises(ValidationError, match="does not take 'quantifier'"):
        _verifier(op="absent", quantifier="none")


def test_a_value_op_with_a_quantifier_still_parses():
    _verifier(op="gte", value=1, path="status.readyReplicas", quantifier="all")


def test_exists_with_a_path_and_a_quantifier_still_parses():
    # `exists` with a path is a per-object predicate, so a quantifier over it
    # is meaningful and must remain legal (e.g. opa-remediation, cve-remediation).
    _verifier(
        op="exists",
        path="results[?(@.result=='fail')]",
        quantifier="none",
    )


def test_it_is_registered_under_resource_property():
    node = parse_node({"type": "resource_property", "kind": "deployment", "op": "exists"})
    assert isinstance(node, ResourcePropertyVerifier)


# -- operators ----------------------------------------------------------


@pytest.mark.parametrize(
    ("op", "value", "expected"),
    [
        ("eq", 2, True),
        ("eq", 3, False),
        ("ne", 3, True),
        ("gt", 1, True),
        ("gt", 2, False),
        ("gte", 2, True),
        ("lt", 3, True),
        ("lte", 2, True),
        ("lte", 1, False),
    ],
)
def test_numeric_operators(op, value, expected):
    with patch(_GET, return_value=_deployment()):
        result = _verifier(
            op=op, value=value, path="status.readyReplicas", resource_name="web"
        ).verify(0.0)
    assert result.success is expected


def test_contains_operator_on_a_string():
    with patch(_GET, return_value=_deployment()):
        result = _verifier(
            op="contains",
            value="shop",
            path="metadata.namespace",
            resource_name="web",
        ).verify(0.0)
    assert result.success is True


def test_matches_operator_is_a_regex():
    with patch(_GET, return_value=_deployment()):
        result = _verifier(
            op="matches",
            value=r"^web:\d+$",
            path="spec.template.spec.containers[1].image",
            resource_name="web",
        ).verify(0.0)
    assert result.success is True


def test_exists_passes_when_the_path_resolves():
    with patch(_GET, return_value=_deployment()):
        result = _verifier(op="exists", path="status.readyReplicas", resource_name="web").verify(
            0.0
        )
    assert result.success is True


def test_exists_fails_when_the_path_does_not_resolve():
    with patch(_GET, return_value=_deployment()):
        result = _verifier(op="exists", path="status.noSuchField", resource_name="web").verify(0.0)
    assert result.success is False


# -- match resolution ---------------------------------------------------


def test_zero_matches_fails_a_scalar_op():
    with patch(_GET, return_value=_items()):
        result = _verifier(
            op="gte", value=1, path="status.readyReplicas", selector="app=web"
        ).verify(0.0)
    assert result.success is False
    assert "no deployment matched" in result.reason


def test_absent_passes_on_zero_matches():
    with patch(_GET, return_value=_items()):
        result = _verifier(op="absent", selector="app=web", namespace="default").verify(0.0)
    assert result.success is True


def test_absent_fails_when_something_matched():
    with patch(_GET, return_value=_items(_deployment())):
        result = _verifier(op="absent", selector="app=web", namespace="default").verify(0.0)
    assert result.success is False


def test_exists_with_no_path_passes_on_any_match():
    with patch(_GET, return_value=_items(_deployment(), _deployment("api"))):
        result = _verifier(op="exists", selector="app=web").verify(0.0)
    assert result.success is True


def _object_with_results(*results):
    return {
        "kind": "Pod",
        "metadata": {"name": "web", "namespace": "shop"},
        "results": [{"result": result} for result in results],
    }


def test_exists_with_a_path_and_quantifier_none_fails_when_something_matches():
    # This is the fail-open regression check: `exists` with a path is a
    # per-object predicate, so `quantifier: none` must actually be honoured
    # rather than silently discarded. An object with a failing result must
    # flip the check to failure.
    with patch(_GET, return_value=_object_with_results("pass", "fail")):
        result = _verifier(
            op="exists",
            path="results[?(@.result=='fail')]",
            resource_name="web",
            quantifier="none",
        ).verify(0.0)
    assert result.success is False


def test_exists_with_a_path_and_quantifier_none_passes_when_nothing_matches():
    with patch(_GET, return_value=_object_with_results("pass", "pass")):
        result = _verifier(
            op="exists",
            path="results[?(@.result=='fail')]",
            resource_name="web",
            quantifier="none",
        ).verify(0.0)
    assert result.success is True


def test_multiple_matches_without_a_quantifier_is_an_explicit_error():
    with patch(_GET, return_value=_items(_deployment("web"), _deployment("api"))):
        result = _verifier(
            op="gte", value=1, path="status.readyReplicas", selector="app=web"
        ).verify(0.0)
    assert result.success is False
    assert "quantifier" in result.reason
    assert "web" in result.reason and "api" in result.reason


@pytest.mark.parametrize("quantifier", ["all", "any", "none"])
def test_zero_matched_objects_fails_closed_for_every_quantifier(quantifier):
    # The zero-object guard runs before the quantifier branch, so all three
    # quantifiers fail closed on zero matches rather than deferring to the
    # quantifier's own vacuous-match semantics (e.g. "all" of an empty set).
    with patch(_GET, return_value=_items()):
        result = _verifier(
            op="gte",
            value=1,
            path="status.readyReplicas",
            selector="app=web",
            quantifier=quantifier,
        ).verify(0.0)
    assert result.success is False
    assert result.reason == "no deployment matched"


# -- quantifiers --------------------------------------------------------


def test_quantifier_all_requires_every_object_to_satisfy_the_op():
    payload = _items(_deployment("web", ready=2), _deployment("api", ready=0))
    with patch(_GET, return_value=payload):
        result = _verifier(
            op="gte",
            value=1,
            path="status.readyReplicas",
            selector="tier=app",
            quantifier="all",
        ).verify(0.0)
    assert result.success is False


def test_quantifier_any_needs_only_one():
    payload = _items(_deployment("web", ready=2), _deployment("api", ready=0))
    with patch(_GET, return_value=payload):
        result = _verifier(
            op="gte",
            value=1,
            path="status.readyReplicas",
            selector="tier=app",
            quantifier="any",
        ).verify(0.0)
    assert result.success is True


def test_quantifier_none_requires_every_object_to_fail_the_op():
    payload = _items(_deployment("web", ready=0), _deployment("api", ready=0))
    with patch(_GET, return_value=payload):
        result = _verifier(
            op="gte",
            value=1,
            path="status.readyReplicas",
            selector="tier=app",
            quantifier="none",
        ).verify(0.0)
    assert result.success is True


# -- within-object multi-match aggregation -------------------------------
#
# A wildcard path can resolve to several values inside a single object (one
# match per container here). ``_evaluate_object`` ANDs the op across those
# matches to produce one pass/fail verdict for the object, and only then does
# ``quantifier`` apply, across the (here, single-element) list of per-object
# verdicts. The "init" container declares no ``resources`` block, so the
# wildcard path yields no match for it at all: it is dropped from the match
# set rather than counted as a failure.


def test_within_object_partial_match_fails_the_and_reduction():
    with patch(_GET, return_value=_multi_container_deployment()):
        result = _verifier(
            op="gte",
            value="100m",
            path=_MULTI_CONTAINER_CPU_PATH,
            resource_name="web",
        ).verify(0.0)
    assert result.success is False
    assert result.reason == (
        "quantifier=all: web: '200m' gte '100m' is True; '50m' gte '100m' is False"
    )


def test_quantifier_none_on_a_partial_within_object_match_passes_vacuously():
    # The AND-reduction across the object's matches already yields False (the
    # sidecar container fails the check), so the single-element list of
    # per-object verdicts is [False]. "none" (none of the objects pass) is
    # then vacuously true for that list, even though one container (web) DID
    # individually satisfy the op. This is the surprising case: "none"
    # describes the already-collapsed per-object AND, not "no container
    # satisfies".
    with patch(_GET, return_value=_multi_container_deployment()):
        result = _verifier(
            op="gte",
            value="100m",
            path=_MULTI_CONTAINER_CPU_PATH,
            resource_name="web",
            quantifier="none",
        ).verify(0.0)
    assert result.success is True
    assert result.reason == (
        "quantifier=none: web: '200m' gte '100m' is True; '50m' gte '100m' is False"
    )


def test_quantifier_any_on_a_partial_within_object_match_still_fails():
    # "any" ranges over objects, not over the matches within one object, so it
    # does not rescue the partial in-object match either: the single object's
    # AND-reduced verdict is still False, and any([False]) is False.
    with patch(_GET, return_value=_multi_container_deployment()):
        result = _verifier(
            op="gte",
            value="100m",
            path=_MULTI_CONTAINER_CPU_PATH,
            resource_name="web",
            quantifier="any",
        ).verify(0.0)
    assert result.success is False
    assert result.reason == (
        "quantifier=any: web: '200m' gte '100m' is True; '50m' gte '100m' is False"
    )


# -- jsonpath filters ---------------------------------------------------


def test_a_filter_predicate_selects_the_right_container():
    with patch(_GET, return_value=_deployment()):
        result = _verifier(
            op="eq",
            value="web:2",
            path='spec.template.spec.containers[?(@.name="web")].image',
            resource_name="web",
        ).verify(0.0)
    assert result.success is True


# -- failure handling ---------------------------------------------------


def test_kubectl_failure_is_a_check_failure_not_a_crash():
    with patch(_GET, side_effect=RuntimeError("connection refused")):
        result = _verifier(op="exists", resource_name="web").verify(0.0)
    assert result.success is False
    assert "connection refused" in result.reason


def test_the_check_name_is_echoed_onto_the_result():
    with patch(_GET, return_value=_deployment()):
        result = _verifier(op="exists", resource_name="web", name="web-up").verify(0.0)
    assert result.name == "web-up"


@pytest.mark.parametrize(
    ("timeout_sec", "expected_timeout"),
    [(0.0, 30.0), (120.0, 120.0)],
)
def test_get_resource_is_called_with_a_floored_timeout(timeout_sec, expected_timeout):
    with patch(_GET, return_value=_deployment()) as mock_get:
        _verifier(op="exists", resource_name="web").verify(timeout_sec)
    assert mock_get.call_args.kwargs["timeout"] == expected_timeout


def test_converge_mode_polls_until_the_property_holds():
    payloads = [_deployment(ready=0), _deployment(ready=0), _deployment(ready=2)]
    with patch(_GET, side_effect=payloads):
        result = _verifier(
            op="gte", value=2, path="status.readyReplicas", resource_name="web"
        ).verify(5.0)
    assert result.success is True
