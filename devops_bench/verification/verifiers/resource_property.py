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

"""Assert a JSONPath property of one or more Kubernetes objects.

This is the general-purpose leaf verifier. Where ``pod_healthy`` and
``scaling_complete`` each answer one fixed question, this one reads any field of
any resource and compares it, which is what most task objectives actually need.

JSONPath rather than a dotted path because filter predicates make checks
order-independent. ``containers[?(@.name="web")].image`` keeps meaning the same
thing when someone injects a sidecar ahead of the app container, where
``containers[0].image`` would silently start checking the wrong one.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal

from jsonpath_ng.ext import parse as _jsonpath_parse
from pydantic import model_validator

from devops_bench.k8s import get_resource
from devops_bench.verification.base import VERIFIERS, BaseVerifier, VerificationResult

__all__ = ["ResourcePropertyVerifier", "to_number"]

_BINARY_SUFFIXES: dict[str, float] = {
    "Ki": 2**10,
    "Mi": 2**20,
    "Gi": 2**30,
    "Ti": 2**40,
    "Pi": 2**50,
    "Ei": 2**60,
}

_DECIMAL_SUFFIXES: dict[str, float] = {
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
    "P": 1e15,
    "E": 1e18,
}

_ORDERING_OPS = ("gt", "gte", "lt", "lte")
_VALUE_OPS = ("eq", "ne", "gt", "gte", "lt", "lte", "contains", "matches")
_SET_OPS = ("exists", "absent")

# A single kubectl call needs a hard bound even when the entry's own deadline is
# zero. An assert-mode entry passes timeout_sec=0.0, which as a subprocess
# timeout would mean "give up immediately"; this floor is what actually stops an
# unresponsive API server from hanging the whole benchmark run.
_KUBECTL_TIMEOUT_FLOOR_SEC = 30.0


def to_number(value: Any) -> float | None:
    """Coerce a scalar or Kubernetes quantity string to a float.

    Kubernetes writes resource values as suffixed strings, so ``"192Mi"`` and
    ``"1Gi"`` must compare by magnitude rather than lexically. Returns ``None``
    when the value is not a quantity, which callers treat as "not comparable".
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None

    for suffix, factor in _BINARY_SUFFIXES.items():
        if text.endswith(suffix):
            try:
                return float(text[: -len(suffix)]) * factor
            except ValueError:
                return None

    factor = _DECIMAL_SUFFIXES.get(text[-1])
    if factor is not None:
        try:
            return float(text[:-1]) * factor
        except ValueError:
            return None

    try:
        return float(text)
    except ValueError:
        return None


def _apply_op(op: str, actual: Any, expected: Any) -> tuple[bool, str]:
    """Apply one comparison operator, returning the verdict and a reason."""
    if op in _ORDERING_OPS:
        left = to_number(actual)
        right = to_number(expected)
        if left is None or right is None:
            return False, f"op {op!r} needs numbers, got {actual!r} and {expected!r}"
        outcome = {
            "gt": left > right,
            "gte": left >= right,
            "lt": left < right,
            "lte": left <= right,
        }[op]
        return outcome, f"{actual!r} {op} {expected!r} is {outcome}"

    if op in ("eq", "ne"):
        left = to_number(actual)
        right = to_number(expected)
        equal = left == right if left is not None and right is not None else actual == expected
        outcome = equal if op == "eq" else not equal
        return outcome, f"{actual!r} {op} {expected!r} is {outcome}"

    if op == "contains":
        try:
            outcome = expected in actual
        except TypeError:
            return False, f"op 'contains' does not apply to {type(actual).__name__}"
        return outcome, f"{actual!r} contains {expected!r} is {outcome}"

    if op == "matches":
        if not isinstance(actual, str):
            return False, f"op 'matches' needs a string, got {type(actual).__name__}"
        outcome = re.search(str(expected), actual) is not None
        return outcome, f"{actual!r} matches {expected!r} is {outcome}"

    return False, f"unhandled op {op!r}"


@lru_cache(maxsize=256)
def _compile(path: str) -> Any:
    """Compile a JSONPath expression once and reuse it across poll iterations."""
    return _jsonpath_parse(path)


def _object_name(obj: Any) -> str:
    """Best-effort display name for a matched object."""
    if isinstance(obj, dict):
        metadata = obj.get("metadata")
        if isinstance(metadata, dict):
            name = metadata.get("name")
            if isinstance(name, str):
                return name
    return "<unnamed>"


@VERIFIERS.register("resource_property")
class ResourcePropertyVerifier(BaseVerifier):
    """Compare a JSONPath property of matched Kubernetes objects.

    The field is ``resource_name`` rather than ``name`` because ``BaseVerifier``
    already uses ``name`` for the check's own label, which is what lands on
    :attr:`VerificationResult.name`.
    """

    type: Literal["resource_property"]
    kind: str
    resource_name: str | None = None
    selector: str | None = None
    namespace: str | None = None
    path: str | None = None
    op: Literal["eq", "ne", "gt", "gte", "lt", "lte", "exists", "absent", "contains", "matches"]
    value: Any = None
    quantifier: Literal["all", "any", "none"] | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> ResourcePropertyVerifier:
        """Reject combinations that cannot mean anything at evaluation time."""
        if self.resource_name and self.selector:
            msg = "resource_property takes 'resource_name' or 'selector', not both"
            raise ValueError(msg)
        if self.op not in _SET_OPS and not self.path:
            raise ValueError(f"op {self.op!r} requires 'path'")
        if self.op == "absent" and self.path:
            msg = "op 'absent' applies to the matched object set and does not take 'path'"
            raise ValueError(msg)
        # Scoped deliberately: `exists` WITH a path is an ordinary per-object
        # predicate and a quantifier over it is meaningful. Only the set-level
        # forms discard the quantifier silently, which is what makes them a
        # fail-open rather than a mistake the author can see.
        if self.op == "absent" and self.quantifier:
            msg = "op 'absent' applies to the matched object set and does not take 'quantifier'"
            raise ValueError(msg)
        if self.op == "exists" and not self.path and self.quantifier:
            msg = (
                "op 'exists' without 'path' applies to the matched object set "
                "and does not take 'quantifier'"
            )
            raise ValueError(msg)
        if self.op in _VALUE_OPS and self.value is None:
            raise ValueError(f"op {self.op!r} requires 'value'")
        return self

    def verify(self, timeout_sec: float) -> VerificationResult:
        """Poll the property until it holds or the budget runs out."""
        return self._poll_to_result(lambda: self._check(timeout_sec), timeout_sec)

    def _check(self, timeout_sec: float) -> tuple[bool, str, dict[str, Any] | None]:
        """One evaluation pass: fetch, resolve matches, apply the operator."""
        try:
            payload = get_resource(
                self.kind,
                self.resource_name,
                selector=self.selector,
                namespace=self.namespace,
                kubeconfig=self.kubeconfig,
                timeout=max(timeout_sec, _KUBECTL_TIMEOUT_FLOOR_SEC),
            )
        except Exception as exc:  # noqa: BLE001 - a kubectl failure is a check failure
            return False, f"kubectl get {self.kind} failed: {exc}", None

        items = payload.get("items")
        objects = items if isinstance(items, list) else [payload]
        names = [_object_name(obj) for obj in objects]
        raw: dict[str, Any] = {"matched": len(objects), "names": names}

        if self.op == "absent":
            if objects:
                return False, f"{len(objects)} matching {self.kind} found: {names}", raw
            return True, f"no matching {self.kind}", raw

        if not objects:
            return False, f"no {self.kind} matched", raw

        if self.op == "exists" and self.path is None:
            return True, f"{len(objects)} matching {self.kind} found: {names}", raw

        if len(objects) > 1 and self.quantifier is None:
            reason = (
                f"{len(objects)} objects matched ({names}); set 'quantifier' to "
                "'all', 'any', or 'none' to apply the check across all of them"
            )
            return False, reason, raw

        outcomes = [self._evaluate_object(obj) for obj in objects]
        passed = [ok for ok, _ in outcomes]
        quantifier = self.quantifier or "all"
        if quantifier == "all":
            success = all(passed)
        elif quantifier == "any":
            success = any(passed)
        else:
            success = not any(passed)

        detail = "; ".join(
            f"{name}: {why}" for name, (_, why) in zip(names, outcomes, strict=False)
        )
        return success, f"quantifier={quantifier}: {detail}", raw

    def _evaluate_object(self, obj: Any) -> tuple[bool, str]:
        """Apply the operator to one object's path matches.

        A path that resolves to several values inside a single object must
        satisfy the operator for every one of them. The ``quantifier`` field
        ranges over matched objects, not over matches within an object.
        """
        assert self.path is not None  # guaranteed by _check_shape
        matches = [match.value for match in _compile(self.path).find(obj)]

        if self.op == "exists":
            found = bool(matches)
            return found, f"path {self.path!r} resolved to {len(matches)} value(s)"

        if not matches:
            return False, f"path {self.path!r} did not resolve"

        results = [_apply_op(self.op, found, self.value) for found in matches]
        return all(ok for ok, _ in results), "; ".join(why for _, why in results)
