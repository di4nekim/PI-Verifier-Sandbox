"""Verifier to check if all submissions were graded."""

import json
from typing import Dict, Any, List
from pathlib import Path


class CompletenessVerifier:
    """
    Verifies that the agent graded all student submissions.

    Measures trajectory quality by checking if the agent completed
    the full grading workflow.
    """

    def __init__(self, data_dir: str = "./data"):
        """
        Initialize completeness verifier.

        Args:
            data_dir: Path to data directory
        """
        self.data_dir = Path(data_dir)
        self.submissions_dir = self.data_dir / "submissions"

    def verify(self, trace: List[Dict[str, Any]], graded_dir: Path) -> Dict[str, Any]:
        """
        Verify that all submissions were graded.

        Args:
            trace: Trace of agent actions
            graded_dir: Directory containing graded feedback files

        Returns:
            Dict with verification results
        """
        # Count total submissions
        total_submissions = len(list(self.submissions_dir.glob("student_*_submission.py")))

        # Count graded submissions
        graded_files = list(graded_dir.glob("student_*_feedback.txt"))
        num_graded = len(graded_files)

        # Extract graded student IDs from trace
        graded_students = set()
        for step in trace:
            if step.get("tool") == "write_feedback":
                args = step.get("args", {})
                student_id = args.get("student_id")
                if student_id:
                    graded_students.add(student_id)

        # Calculate metrics
        completion_rate = num_graded / total_submissions if total_submissions > 0 else 0
        all_graded = num_graded == total_submissions

        # Generate summary report
        summary_exists = (graded_dir / "summary_report.txt").exists()

        return {
            "passed": all_graded and summary_exists,
            "completion_rate": completion_rate,
            "total_submissions": total_submissions,
            "num_graded": num_graded,
            "graded_students": sorted(list(graded_students)),
            "summary_generated": summary_exists,
            "score": 1.0 if all_graded and summary_exists else completion_rate,
        }

    def __call__(self, env, trace: List[Dict[str, Any]]) -> float:
        """
        Evaluate the environment trace.

        Args:
            env: The grading environment
            trace: Trace of agent actions

        Returns:
            Score between 0 and 1
        """
        graded_dir = env.graded_dir
        result = self.verify(trace, graded_dir)
        return result["score"]
