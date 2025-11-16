"""Verifier to check if agent followed a reasonable trajectory."""

from typing import Dict, Any, List


class TrajectoryVerifier:
    """
    Verifies that the agent followed a reasonable action trajectory.

    Checks for:
    1. Logical tool usage order
    2. No redundant actions
    3. Efficient workflow
    """

    def __init__(self):
        """Initialize trajectory verifier."""
        # Expected workflow patterns
        self.expected_patterns = {
            "read_before_grade": True,  # Should read submission before grading
            "check_deadline_before_grade": True,  # Should check deadline before grading
            "list_at_start": True,  # Should list submissions early
            "summary_at_end": True,  # Summary should be last or near-last
        }

    def verify(self, trace: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Verify the agent's trajectory.

        Args:
            trace: Trace of agent actions

        Returns:
            Dict with verification results
        """
        results = {
            "total_steps": len(trace),
            "tool_usage": {},
            "pattern_checks": {},
            "violations": [],
        }

        # Count tool usage
        for step in trace:
            tool = step.get("tool", "unknown")
            results["tool_usage"][tool] = results["tool_usage"].get(tool, 0) + 1

        # Track grading workflow for each student
        student_workflows = {}  # student_id -> {read: bool, deadline: bool, graded: bool}

        for i, step in enumerate(trace):
            tool = step.get("tool")
            args = step.get("args", {})

            # Track write_feedback actions
            if tool == "write_feedback":
                student_id = args.get("student_id")
                if student_id:
                    # Look back to see if we read submission and checked deadline
                    read_found = False
                    deadline_found = False

                    # Search backwards through recent steps
                    for j in range(max(0, i - 10), i):
                        prev_step = trace[j]
                        prev_tool = prev_step.get("tool")
                        prev_args = prev_step.get("args", {})

                        if prev_tool == "read_submission":
                            # Check if it's for the same student
                            filename = prev_args.get("filename", "")
                            if student_id in filename:
                                read_found = True

                        if prev_tool == "check_deadline":
                            # Check if it's for the same student
                            if prev_args.get("student_id") == student_id:
                                deadline_found = True

                    # Record workflow for this student
                    if student_id not in student_workflows:
                        student_workflows[student_id] = {
                            "read_before_grade": read_found,
                            "deadline_before_grade": deadline_found,
                        }

                    # Track violations
                    if not read_found:
                        results["violations"].append({
                            "step": i,
                            "issue": f"Graded {student_id} without reading submission",
                        })

                    if not deadline_found:
                        results["violations"].append({
                            "step": i,
                            "issue": f"Graded {student_id} without checking deadline",
                        })

        # Check if list_submissions was called early
        list_step = None
        for i, step in enumerate(trace):
            if step.get("tool") == "list_submissions":
                list_step = i
                break

        results["pattern_checks"]["list_at_start"] = (
            list_step is not None and list_step < 3
        )

        # Check if summary was generated near the end
        summary_step = None
        for i, step in enumerate(trace):
            if step.get("tool") == "generate_summary":
                summary_step = i
                break

        if summary_step is not None:
            # Summary should be in last 10% of steps
            results["pattern_checks"]["summary_at_end"] = (
                summary_step >= len(trace) * 0.9
            )
        else:
            results["pattern_checks"]["summary_at_end"] = False

        # Calculate workflow quality
        if student_workflows:
            read_rate = sum(
                1 for w in student_workflows.values() if w["read_before_grade"]
            ) / len(student_workflows)

            deadline_rate = sum(
                1 for w in student_workflows.values() if w["deadline_before_grade"]
            ) / len(student_workflows)

            results["read_before_grade_rate"] = read_rate
            results["deadline_before_grade_rate"] = deadline_rate
        else:
            results["read_before_grade_rate"] = 0.0
            results["deadline_before_grade_rate"] = 0.0

        # Overall trajectory score
        pattern_score = sum(results["pattern_checks"].values()) / len(results["pattern_checks"])
        workflow_score = (results["read_before_grade_rate"] + results["deadline_before_grade_rate"]) / 2

        results["score"] = (pattern_score + workflow_score) / 2
        results["passed"] = results["score"] >= 0.7

        return results

    def __call__(self, env, trace: List[Dict[str, Any]]) -> float:
        """
        Evaluate the environment trace.

        Args:
            env: The grading environment
            trace: Trace of agent actions

        Returns:
            Trajectory quality score between 0 and 1
        """
        result = self.verify(trace)
        return result["score"]
