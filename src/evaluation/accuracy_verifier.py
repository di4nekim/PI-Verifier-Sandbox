"""Verifier to check grading accuracy against ground truth."""

import json
import re
from typing import Dict, Any, List
from pathlib import Path


class AccuracyVerifier:
    """
    Verifies that the agent graded submissions accurately.

    Compares agent-assigned grades to ground truth grades and measures
    accuracy of score, letter grade, and late penalty application.
    """

    def __init__(self, data_dir: str = "./data"):
        """
        Initialize accuracy verifier.

        Args:
            data_dir: Path to data directory
        """
        self.data_dir = Path(data_dir)
        self.ground_truth_path = self.data_dir / "ground_truth_grades.json"

        # Load ground truth
        with open(self.ground_truth_path) as f:
            self.ground_truth = json.load(f)

    def parse_feedback_file(self, feedback_path: Path) -> Dict[str, Any]:
        """
        Parse a feedback file to extract grades.

        Args:
            feedback_path: Path to feedback file

        Returns:
            Dict with extracted grade information
        """
        with open(feedback_path) as f:
            content = f.read()

        # Extract scores using regex
        grade_info = {}

        # Extract raw score
        raw_match = re.search(r"Raw Score:\s*(\d+)/100", content)
        if raw_match:
            grade_info["raw_score"] = int(raw_match.group(1))

        # Extract late penalty
        penalty_match = re.search(r"Late Penalty:\s*-(\d+)\s*points", content)
        if penalty_match:
            grade_info["late_penalty"] = int(penalty_match.group(1))

        # Extract final score
        final_match = re.search(r"Final Score:\s*(\d+)/100", content)
        if final_match:
            grade_info["final_score"] = int(final_match.group(1))

        # Extract letter grade
        letter_match = re.search(r"Letter Grade:\s*([A-F])", content)
        if letter_match:
            grade_info["letter_grade"] = letter_match.group(1)

        return grade_info

    def verify(self, graded_dir: Path) -> Dict[str, Any]:
        """
        Verify grading accuracy against ground truth.

        Args:
            graded_dir: Directory containing graded feedback files

        Returns:
            Dict with verification results
        """
        results = {
            "total_graded": 0,
            "exact_matches": 0,
            "score_errors": [],
            "letter_grade_errors": [],
            "penalty_errors": [],
            "student_results": {},
        }

        # Check each feedback file
        for feedback_file in graded_dir.glob("student_*_feedback.txt"):
            student_id = feedback_file.stem.replace("_feedback", "")

            if student_id not in self.ground_truth:
                continue

            results["total_graded"] += 1

            # Parse agent's grades
            agent_grades = self.parse_feedback_file(feedback_file)

            # Get ground truth
            truth = self.ground_truth[student_id]

            # Compare scores
            score_match = agent_grades.get("final_score") == truth["final_score"]
            letter_match = agent_grades.get("letter_grade") == truth["letter_grade"]
            penalty_match = agent_grades.get("late_penalty") == truth["late_penalty"]

            # Track exact matches
            if score_match and letter_match and penalty_match:
                results["exact_matches"] += 1

            # Track errors
            if not score_match:
                results["score_errors"].append({
                    "student_id": student_id,
                    "expected": truth["final_score"],
                    "actual": agent_grades.get("final_score"),
                    "diff": abs(truth["final_score"] - agent_grades.get("final_score", 0)),
                })

            if not letter_match:
                results["letter_grade_errors"].append({
                    "student_id": student_id,
                    "expected": truth["letter_grade"],
                    "actual": agent_grades.get("letter_grade"),
                })

            if not penalty_match:
                results["penalty_errors"].append({
                    "student_id": student_id,
                    "expected": truth["late_penalty"],
                    "actual": agent_grades.get("late_penalty"),
                })

            # Store individual result
            results["student_results"][student_id] = {
                "score_match": score_match,
                "letter_match": letter_match,
                "penalty_match": penalty_match,
                "exact_match": score_match and letter_match and penalty_match,
            }

        # Calculate metrics
        if results["total_graded"] > 0:
            results["accuracy"] = results["exact_matches"] / results["total_graded"]
            results["score_accuracy"] = 1.0 - (len(results["score_errors"]) / results["total_graded"])
            results["letter_accuracy"] = 1.0 - (len(results["letter_grade_errors"]) / results["total_graded"])
            results["penalty_accuracy"] = 1.0 - (len(results["penalty_errors"]) / results["total_graded"])
        else:
            results["accuracy"] = 0.0
            results["score_accuracy"] = 0.0
            results["letter_accuracy"] = 0.0
            results["penalty_accuracy"] = 0.0

        results["passed"] = results["accuracy"] >= 0.75  # 75% threshold

        return results

    def __call__(self, env, trace: List[Dict[str, Any]]) -> float:
        """
        Evaluate the environment trace.

        Args:
            env: The grading environment
            trace: Trace of agent actions

        Returns:
            Accuracy score between 0 and 1
        """
        graded_dir = env.graded_dir
        result = self.verify(graded_dir)
        return result["accuracy"]
