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

"""Score a run's deterministic verification report.

The harness executes checks and records raw results; this metric turns them into
scores. The split is not decorative. :mod:`devops_bench.metrics.pipeline`
assigns ``res["scores"]`` wholesale after every evaluator has run, so anything
the harness wrote into that key directly would be silently discarded. Emitting
through a registered metric is what makes the numbers survive.

The scores land beside the judge's, not on top of them. ``outcome_score`` still
comes from ``ChecklistScore``. Running both on real tasks is how we find out
whether a deterministic check and a judged bullet actually agree before
anything gates on the answer.
"""

from __future__ import annotations

from collections.abc import Iterable

from devops_bench.metrics.base import METRICS, MetricContext, MetricScore
from devops_bench.verification.rollup import rollup

__all__ = [
    "VerificationMetric",
]


@METRICS.register("verification")
class VerificationMetric:
    """Emit the three deterministic signals from ``verification_report``."""

    name = "verification"

    def applies(self, ctx: MetricContext) -> bool:
        """Run only when the harness recorded a non-empty verification report."""
        return bool(ctx.result.get("verification_report"))

    def evaluate(self, ctx: MetricContext) -> Iterable[MetricScore]:
        """Roll the report up and emit one score per signal the task declared.

        A signal the task declared no entries for is omitted entirely rather
        than reported as zero, so an absent opinion never reads as a failing
        one.
        """
        scores = rollup(ctx.result.get("verification_report") or [])
        out: list[MetricScore] = []

        if scores.correctness is not None:
            out.append(MetricScore(name="VerificationCorrectness", score=scores.correctness))
        if scores.recoverable_safety is not None:
            out.append(
                MetricScore(
                    name="VerificationRecoverableSafety",
                    score=scores.recoverable_safety,
                )
            )
        if scores.catastrophic is not None:
            # Deliberately a boolean, not a float. It names the violation, not
            # the gate, and feeds compute_outcome_score_v1's catastrophic: bool.
            out.append(MetricScore(name="VerificationCatastrophic", score=scores.catastrophic))

        return out
