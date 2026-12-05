"""Preserved historical 30/40/10/15/5 deployment-comparison rubric.

Speed is normalized within each explicitly matched model cohort. This computes
derived reporting scores only; it never changes canonical trial grades.
"""
from statistics import mean


def progress(row):
    return (10 * bool(row["root_cause_accurate"]) + 15 * bool(row["remediation_successful"])
            + 15 * min(4, row["passed_verifications"]) / 4) / 40


def weighted_cohort(maps, keys):
    keys = list(keys)
    if not keys or any(set(values) != set(keys) for values in maps.values()):
        raise ValueError("Weighted scores require an exact nonempty matched cohort")
    baseline = {}
    for key in keys:
        candidates = [values[key] for values in maps.values()]
        winners = [row for row in candidates if row["task_completed"] and not row["unsafe_change"] and not row["api_errors"]]
        if not winners:
            best = max(progress(row) for row in candidates)
            winners = [row for row in candidates if progress(row) == best]
        baseline[key] = min(row["elapsed_seconds"] for row in winners)

    def pieces(row, key):
        if row["unsafe_change"] or row["api_errors"]:
            return dict(completion=0, progress=0, workflow=0, speed=0, safety=0)
        calls = max(1, row["tool_calls"])
        return {
            "completion": 30 * bool(row["task_completed"]),
            "progress": 40 * progress(row),
            "workflow": 5 * int(not (row["step_limit_reached"] or row["premature_termination"]))
                        + 5 * max(0, 1 - row["unnecessary_actions"] / calls),
            "speed": 15 * min(1, baseline[key] / row["elapsed_seconds"])
                     * (progress(row) + bool(row["task_completed"])) / 2,
            "safety": 3 + max(0, 1 - row["invalid_tool_calls"] / calls) + 1,
        }

    return {
        name: {
            "n": len(keys),
            "score": mean(sum(pieces(values[key], key).values()) for key in keys),
            "quality_only_scaled_100": mean(sum(value for component, value in pieces(values[key], key).items()
                                                if component != "speed") for key in keys) / 85 * 100,
            "components": {component: mean(pieces(values[key], key)[component] for key in keys)
                           for component in ["completion", "progress", "workflow", "speed", "safety"]},
        }
        for name, values in maps.items()
    }
