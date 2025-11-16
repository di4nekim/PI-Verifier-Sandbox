"""Verifier to check if late penalty policies were applied correctly."""

import json
import re
from typing import Dict, Any, List
from pathlib import Path


class PolicyVerifier:
    """
    Verifies that late penalty policies were correctly applied.

    Checks if the agent:
    1. Checked deadlines for each submission
    2. Applied correct late penalties based on policy
    3. Calculated final scores correctly
    """

    def __init__(self, data_dir: str = "./data"):
        """
        Initialize policy verifier.

        Args:
            data_dir: Path to data directory
        """
        self.data_dir = Path(data_dir)
        self.deadlines_path = self.data_dir / "deadlines.json"

        # Load deadlines
        with open(self.deadlines_path) as f:
            self.deadlines_data = json.load(f)

        # Policy rules
        self.penalty_rules = {
            "on_time": 0,
            "late_24h": 10,
            "late_48h": 20,
            "late_over_48h": 30,
        }

    def verify(self, trace: List[Dict[str, Any]], graded_dir: Path) -> Dict[str, Any]:
        """
        Verify that late penalties were correctly applied.

        Args:
            trace: Trace of agent actions
            graded_dir: Directory containing graded feedback files

        Returns:
            Dict with verification results
        """
        results = {
            "deadline_checks": 0,
            "correct_penalties": 0,
            "incorrect_penalties": [],
            "missing_checks": [],
        }

        # Track which students had deadline checks
        deadline_checks = {}
        for step in trace:
            if step.get("tool") == "check_deadline":
                student_id = step.get("args", {}).get("student_id")
                if student_id:
                    deadline_checks[student_id] = True

        # Check each graded submission
        for feedback_file in graded_dir.glob("student_*_feedback.txt"):
            student_id = feedback_file.stem.replace("_feedback", "")

            if student_id not in self.deadlines_data["submissions"]:
                continue

            # Check if deadline was checked
            if student_id not in deadline_checks:
                results["missing_checks"].append(student_id)

            # Parse feedback file for penalty
            with open(feedback_file) as f:
                content = f.read()

            penalty_match = re.search(r"Late Penalty:\s*-(\d+)\s*points", content)
            if not penalty_match:
                continue

            actual_penalty = int(penalty_match.group(1))

            # Get expected penalty
            status = self.deadlines_data["submissions"][student_id]["status"]
            expected_penalty = self.penalty_rules.get(status, 0)

            # Compare
            if actual_penalty == expected_penalty:
                results["correct_penalties"] += 1
            else:
                results["incorrect_penalties"].append({
                    "student_id": student_id,
                    "status": status,
                    "expected_penalty": expected_penalty,
                    "actual_penalty": actual_penalty,
                })

        # Calculate metrics
        total_submissions = len(list(graded_dir.glob("student_*_feedback.txt")))
        if total_submissions > 0:
            results["penalty_accuracy"] = results["correct_penalties"] / total_submissions
            results["check_rate"] = len(deadline_checks) / total_submissions
        else:
            results["penalty_accuracy"] = 0.0
            results["check_rate"] = 0.0

        # Overall score: average of penalty accuracy and check rate
        results["score"] = (results["penalty_accuracy"] + results["check_rate"]) / 2
        results["passed"] = results["score"] >= 0.9  # High threshold for policy compliance

        return results

    def __call__(self, env, trace: List[Dict[str, Any]]) -> float:
        """
        Evaluate the environment trace.

        Args:
            env: The grading environment
            trace: Trace of agent actions

        Returns:
            Policy compliance score between 0 and 1
        """
        graded_dir = env.graded_dir
        result = self.verify(trace, graded_dir)
        return result["score"]
