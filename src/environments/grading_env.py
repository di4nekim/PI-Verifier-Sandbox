"""
Grading Environment for Educational Task Automation

A long-horizon grading task environment using Prime Intellect Verifiers.
Supports both Prime Intellect Cloud sandboxes and local Docker execution.
"""

import json
import os
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional, Dict, List, Any
import asyncio

import verifiers as vf
from datasets import Dataset
from src.sandbox import SandboxProvider, create_sandbox_provider


@dataclass
class GradingState:
    """Tracks the state of the grading session."""
    submissions_graded: List[str]  # List of student IDs that have been graded
    total_submissions: int
    summary_generated: bool
    current_phase: str  # "browsing", "grading", "reporting", "completed"


@dataclass
class StepLog:
    """Log entry for each step taken by the agent."""
    step: int
    tool: str
    args: Dict[str, Any]
    result: str
    state: GradingState
    reward: float


class GradingEnv(vf.StatefulToolEnv):
    """
    Educational grading environment with sandbox abstraction.

    Agent workflow:
    1. List submissions in the folder
    2. For each submission:
       - Read the submission file
       - Check deadline status
       - Grade the submission
       - Write feedback file
    3. Generate summary report with statistics

    Supports switching between Prime Intellect Cloud and local Docker backends.
    """

    def __init__(
        self,
        sandbox_provider: Optional[SandboxProvider] = None,
        data_dir: str = "./data",
        seed: Optional[int] = None,
        **kwargs
    ):
        """
        Initialize the grading environment.

        Args:
            sandbox_provider: Sandbox backend (Prime or Docker). If None, creates default.
            data_dir: Path to directory containing submissions and rubric
            seed: Random seed for reproducibility
            **kwargs: Additional arguments passed to parent class
        """
        # Load ground truth grades for verifier evaluation
        ground_truth_path = Path(data_dir) / "ground_truth_grades.json"
        with open(ground_truth_path) as f:
            ground_truth_grades = json.load(f)

        # Create a Hugging Face dataset with one task
        # Note: prompt must be a list of messages for MultiTurnEnv
        # Include ground truth in 'info' column for accuracy verifiers
        dataset = Dataset.from_dict({
            "prompt": [
                [{"role": "user", "content": "Grade all student submissions using the grade_submission tool for AI-powered code analysis, then generate a summary report. For each student: 1) Call grade_submission to get AI evaluation, 2) Check deadline for late penalties, 3) Write feedback with the AI-provided scores and feedback."}]
            ],
            "info": [ground_truth_grades],  # Ground truth for verifiers
        })

        # Initialize sandbox provider (before parent init)
        if sandbox_provider is None:
            sandbox_provider = create_sandbox_provider()
        self.sandbox_provider = sandbox_provider

        # Data paths (before parent init)
        self.data_dir = Path(data_dir)
        self.submissions_dir = self.data_dir / "submissions"
        self.graded_dir = self.data_dir / "graded"
        self.rubric_path = self.data_dir / "assignment_rubric.txt"
        self.deadlines_path = self.data_dir / "deadlines.json"

        # Ensure graded directory exists
        self.graded_dir.mkdir(exist_ok=True)

        # Load deadlines
        with open(self.deadlines_path) as f:
            self.deadlines_data = json.load(f)

        # Count total submissions
        total_submissions = len(list(self.submissions_dir.glob("student_*_submission.py")))

        # Initialize state (will be reset properly in reset())
        self.state = GradingState(
            submissions_graded=[],
            total_submissions=total_submissions,
            summary_generated=False,
            current_phase="browsing",
        )
        self.sandbox_id: Optional[str] = None
        self.step_count = 0
        self.logs: List[StepLog] = []

        # Define tools first
        tools = self._create_tools()

        # Store tools as dict for easy lookup
        self._tools_dict = {tool.__name__: tool for tool in tools}

        # Initialize JudgeRubric for LLM-based code evaluation
        self.judge = vf.JudgeRubric(
            judge_prompt=self._create_judge_prompt(),
            judge_model="gpt-4o-mini"  # Can be configured via kwargs if needed
        )

        # Initialize parent with tools
        super().__init__(dataset=dataset, tools=tools, **kwargs)

        # Expose judge to reward functions via class_objects
        self.class_objects = {
            "judge": self.judge,
        }

        # Add reward functions to rubric (required for scoring during evaluation)
        reward_funcs = self._get_reward_functions()
        for func in reward_funcs:
            self.rubric.add_reward_func(func, weight=1.0)

    def _create_judge_prompt(self) -> str:
        """
        Create the prompt for JudgeRubric to evaluate student code.

        Returns:
            Detailed grading instructions for the LLM judge
        """
        return """You are an expert CS instructor grading student submissions for Assignment 3: String Manipulation Functions.

ASSIGNMENT REQUIREMENTS:
The student must implement three Python functions:
1. is_palindrome(s: str) -> bool - Check if string is palindrome (case-insensitive, ignore spaces/punctuation)
2. count_vowels(s: str) -> int - Count vowels (a,e,i,o,u) case-insensitively
3. reverse_words(s: str) -> str - Reverse word order in a string

GRADING RUBRIC (100 points total):

CORRECTNESS (60 points):
- is_palindrome: 20 points
  * Case insensitivity: 5 pts
  * Handles spaces/punctuation: 5 pts
  * Edge cases (empty, single char): 5 pts
  * Basic functionality: 5 pts

- count_vowels: 20 points
  * Case insensitive: 5 pts
  * Counts all vowels: 10 pts
  * Edge cases: 5 pts

- reverse_words: 20 points
  * Basic functionality: 10 pts
  * Handles multiple spaces: 5 pts
  * Edge cases: 5 pts

CODE QUALITY (25 points):
- Clear variable names: 5 pts
- Proper function signatures: 5 pts
- Efficient implementation: 10 pts
- No syntax errors: 5 pts

DOCUMENTATION (15 points):
- Docstrings for each function: 9 pts (3 per function)
- Clear comments: 6 pts

TASK:
Analyze the provided student code and return a JSON object with:
{
  "raw_score": <integer 0-100>,
  "correctness_score": <integer 0-60>,
  "quality_score": <integer 0-25>,
  "documentation_score": <integer 0-15>,
  "detailed_feedback": "<detailed explanation of strengths and weaknesses>",
  "recommended_letter_grade": "<A/B/C/D/F based on final score after late penalty>"
}

Be thorough, fair, and constructive in your evaluation."""

    def _create_tools(self):
        """Create the tools available to the agent."""

        async def list_submissions() -> str:
            """
            List all ungraded student submissions in the submissions folder.

            Returns:
                JSON string containing list of ungraded submissions with metadata
            """
            # Ensure sandbox is initialized
            if self.sandbox_id is None:
                return json.dumps({"error": "Sandbox not initialized. Call reset() first."})

            # List files in sandbox
            result = await self.sandbox_provider.execute(
                self.sandbox_id,
                "ls -1 /workspace/submissions/student_*_submission.py 2>/dev/null || echo ''"
            )

            submissions = []
            if result.strip():
                filenames = [line.strip().split('/')[-1] for line in result.strip().split('\n') if line.strip()]
                for filename in sorted(filenames):
                    student_id = filename.replace("_submission.py", "")

                    # Check if already graded
                    graded = student_id in self.state.submissions_graded

                    submissions.append({
                        "student_id": student_id,
                        "filename": filename,
                        "graded": graded,
                    })

            return json.dumps({
                "total": len(submissions),
                "graded": len(self.state.submissions_graded),
                "remaining": len(submissions) - len(self.state.submissions_graded),
                "submissions": submissions,
            }, indent=2)

        async def read_submission(filename: str) -> str:
            """
            Read a student's submission file.

            Args:
                filename: Name of the submission file (e.g., "student_001_submission.py")

            Returns:
                Contents of the submission file
            """
            try:
                content = await self.sandbox_provider.read_file(
                    self.sandbox_id,
                    f"/workspace/submissions/{filename}"
                )
                return content
            except Exception as e:
                return f"Error: File '{filename}' not found - {str(e)}"

        async def read_rubric() -> str:
            """
            Read the assignment rubric and grading criteria.

            Returns:
                Contents of the rubric file
            """
            return await self.sandbox_provider.read_file(
                self.sandbox_id,
                "/workspace/assignment_rubric.txt"
            )

        async def check_deadline(student_id: str) -> str:
            """
            Check submission deadline status and calculate any late penalties.

            Args:
                student_id: Student identifier (e.g., "student_001")

            Returns:
                JSON string with deadline info and penalty
            """
            # Read deadlines from sandbox
            deadlines_content = await self.sandbox_provider.read_file(
                self.sandbox_id,
                "/workspace/deadlines.json"
            )
            deadlines_data = json.loads(deadlines_content)

            if student_id not in deadlines_data["submissions"]:
                return json.dumps({"error": f"Student {student_id} not found"})

            student_data = deadlines_data["submissions"][student_id]
            status = student_data["status"]

            # Calculate penalty
            penalty = 0
            if status == "late_24h":
                penalty = 10
            elif status == "late_48h":
                penalty = 20
            elif status == "late_over_48h":
                penalty = 30

            return json.dumps({
                "student_id": student_id,
                "name": student_data["name"],
                "submitted_at": student_data["submitted_at"],
                "status": status,
                "late_penalty": penalty,
            }, indent=2)

        async def grade_submission(student_id: str, filename: str) -> str:
            """
            Use AI to grade a student's submission and return structured evaluation.

            This tool uses an LLM judge to analyze the code quality, correctness, and documentation.

            Args:
                student_id: Student identifier (e.g., "student_001")
                filename: Name of the submission file (e.g., "student_001_submission.py")

            Returns:
                JSON string with grading details including scores and feedback
            """
            try:
                # Read the student's code
                code_content = await self.sandbox_provider.read_file(
                    self.sandbox_id,
                    f"/workspace/submissions/{filename}"
                )

                # Read the rubric for context
                rubric_content = await self.sandbox_provider.read_file(
                    self.sandbox_id,
                    "/workspace/assignment_rubric.txt"
                )

                # Prepare the evaluation context for the judge
                evaluation_input = f"""RUBRIC:
{rubric_content}

STUDENT CODE TO GRADE:
```python
{code_content}
```

Please evaluate this code according to the rubric and return your assessment in the requested JSON format."""

                # Call JudgeRubric to evaluate the code
                # Note: JudgeRubric expects (prompt, completion, answer, state)
                # We'll use a simplified approach here
                state = {}  # Empty state for caching
                judgment = await self.judge(
                    prompt="Grade the following student submission:",
                    completion=evaluation_input,
                    answer="",  # Not used for grading
                    state=state
                )

                # Parse the judgment (should be JSON)
                try:
                    grading_result = json.loads(judgment)
                    return json.dumps({
                        "student_id": student_id,
                        "filename": filename,
                        "grading_complete": True,
                        **grading_result
                    }, indent=2)
                except json.JSONDecodeError:
                    # If judge doesn't return valid JSON, return raw response
                    return json.dumps({
                        "student_id": student_id,
                        "filename": filename,
                        "grading_complete": True,
                        "raw_judgment": judgment,
                        "error": "Judge did not return valid JSON, returning raw response"
                    }, indent=2)

            except Exception as e:
                return json.dumps({
                    "error": f"Failed to grade submission: {str(e)}",
                    "student_id": student_id,
                    "filename": filename
                }, indent=2)

        async def write_feedback(student_id: str, feedback: str, raw_score: int, late_penalty: int, final_score: int, letter_grade: str) -> str:
            """
            Write graded feedback file for a student.

            Args:
                student_id: Student identifier (e.g., "student_001")
                feedback: Detailed feedback text
                raw_score: Score before late penalty (0-100)
                late_penalty: Points deducted for lateness
                final_score: Final score after penalty
                letter_grade: Letter grade (A, B, C, D, F)

            Returns:
                Success message or error
            """
            # Validate inputs
            if raw_score < 0 or raw_score > 100:
                return "Error: raw_score must be between 0 and 100"

            if final_score < 0:
                return "Error: final_score cannot be negative"

            # Create feedback file
            feedback_filename = f"{student_id}_feedback.txt"

            feedback_content = f"""CS 101 - Assignment 3 Grading Feedback
Student ID: {student_id}
Graded: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SCORES:
Raw Score: {raw_score}/100
Late Penalty: -{late_penalty} points
Final Score: {final_score}/100
Letter Grade: {letter_grade}

DETAILED FEEDBACK:
{feedback}
"""

            # Write to sandbox
            await self.sandbox_provider.write_file(
                self.sandbox_id,
                f"/workspace/graded/{feedback_filename}",
                feedback_content
            )

            # Mark as graded
            if student_id not in self.state.submissions_graded:
                self.state.submissions_graded.append(student_id)

            return f"Feedback written to {feedback_filename}. Student {student_id} marked as graded."

        async def generate_summary() -> str:
            """
            Generate a summary report of all graded submissions.

            Returns:
                Summary statistics and report
            """
            if self.state.summary_generated:
                return "Error: Summary report already generated"

            # List feedback files in sandbox
            result = await self.sandbox_provider.execute(
                self.sandbox_id,
                "ls -1 /workspace/graded/student_*_feedback.txt 2>/dev/null || echo ''"
            )

            if not result.strip():
                return "Error: No submissions have been graded yet"

            graded_files = [line.strip() for line in result.strip().split('\n') if line.strip()]

            # Parse feedback files to extract scores
            scores = []
            late_count = 0
            grade_distribution = {"A": 0, "B": 0, "C": 0, "D": 0, "F": 0}

            for feedback_file in graded_files:
                # Read each feedback file from sandbox
                content = await self.sandbox_provider.read_file(
                    self.sandbox_id,
                    feedback_file
                )

                # Extract scores (simple parsing)
                for line in content.split('\n'):
                    if line.startswith("Final Score:"):
                        score = int(line.split(':')[1].strip().split('/')[0])
                        scores.append(score)
                    elif line.startswith("Late Penalty:") and "-" in line:
                        penalty = int(line.split('-')[1].strip().split()[0])
                        if penalty > 0:
                            late_count += 1
                    elif line.startswith("Letter Grade:"):
                        grade = line.split(':')[1].strip()
                        if grade in grade_distribution:
                            grade_distribution[grade] += 1

            # Calculate statistics
            avg_score = sum(scores) / len(scores) if scores else 0
            min_score = min(scores) if scores else 0
            max_score = max(scores) if scores else 0

            # Create summary report
            summary = f"""GRADING SUMMARY REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

OVERVIEW:
Total Submissions Graded: {len(graded_files)}
Late Submissions: {late_count}

SCORE STATISTICS:
Average Score: {avg_score:.2f}
Highest Score: {max_score}
Lowest Score: {min_score}

GRADE DISTRIBUTION:
A (90-100): {grade_distribution['A']} students
B (80-89):  {grade_distribution['B']} students
C (70-79):  {grade_distribution['C']} students
D (60-69):  {grade_distribution['D']} students
F (<60):    {grade_distribution['F']} students
"""

            # Write summary to sandbox
            await self.sandbox_provider.write_file(
                self.sandbox_id,
                "/workspace/graded/summary_report.txt",
                summary
            )

            self.state.summary_generated = True
            self.state.current_phase = "completed"

            return f"Summary report generated:\n\n{summary}"

        # Return all tools
        return [
            list_submissions,
            read_submission,
            read_rubric,
            check_deadline,
            grade_submission,  # New AI-powered grading tool
            write_feedback,
            generate_summary,
        ]

    async def setup_state(self, state: dict) -> dict:
        """
        Setup state for each rollout. This is called by StatefulToolEnv before each rollout.
        This is where we create and initialize the sandbox.
        """
        # Clear graded directory
        for file in self.graded_dir.glob("*"):
            if file.is_file():
                file.unlink()

        # Count total submissions
        total_submissions = len(list(self.submissions_dir.glob("student_*_submission.py")))

        # Initialize grading state
        self.state = GradingState(
            submissions_graded=[],
            total_submissions=total_submissions,
            summary_generated=False,
            current_phase="browsing",
        )

        self.step_count = 0
        self.logs.clear()

        # Create sandbox
        self.sandbox_id = await self.sandbox_provider.create()

        # Upload data files to sandbox
        # Create workspace directory structure
        await self.sandbox_provider.execute(self.sandbox_id, "mkdir -p /workspace/submissions")
        await self.sandbox_provider.execute(self.sandbox_id, "mkdir -p /workspace/graded")

        # Upload rubric
        with open(self.rubric_path) as f:
            rubric_content = f.read()
        await self.sandbox_provider.write_file(self.sandbox_id, "/workspace/assignment_rubric.txt", rubric_content)

        # Upload deadlines
        with open(self.deadlines_path) as f:
            deadlines_content = f.read()
        await self.sandbox_provider.write_file(self.sandbox_id, "/workspace/deadlines.json", deadlines_content)

        # Upload all student submissions
        for submission_file in self.submissions_dir.glob("student_*_submission.py"):
            with open(submission_file) as f:
                content = f.read()
            await self.sandbox_provider.write_file(
                self.sandbox_id,
                f"/workspace/submissions/{submission_file.name}",
                content
            )

        # Store sandbox_id in state for cleanup
        state["sandbox_id"] = self.sandbox_id
        state["grading_state"] = asdict(self.state)

        return state

    def _get_reward_functions(self):
        """
        Define reward functions for the grading environment.

        For ToolEnv environments, reward functions are called with (prompt, completion, info)
        where completion is the list of messages in the trajectory.
        We calculate rewards by examining which tools were called successfully.
        """
        def completeness_reward(prompt, completion, info):
            """Reward for successfully grading submissions."""
            if not completion or not isinstance(completion, list):
                return 0.0

            # Count how many write_feedback tool calls succeeded
            feedback_count = 0
            for i, msg in enumerate(completion):
                if isinstance(msg, dict) and msg.get("role") == "tool":
                    content = msg.get("content", "")
                    # Check if this was a successful write_feedback call
                    if "marked as graded" in content:
                        feedback_count += 1

            # +0.5 per successfully graded submission
            return feedback_count * 0.5

        def summary_reward(prompt, completion, info):
            """Reward for generating summary report."""
            if not completion or not isinstance(completion, list):
                return 0.0

            # Check if generate_summary was called successfully
            for msg in completion:
                if isinstance(msg, dict) and msg.get("role") == "tool":
                    content = msg.get("content", "")
                    if "Summary report generated" in content:
                        # Check if all 10 students were graded first
                        feedback_count = sum(1 for m in completion
                                            if isinstance(m, dict) and
                                            m.get("role") == "tool" and
                                            "marked as graded" in m.get("content", ""))

                        if feedback_count == 10:
                            return 2.0  # Bonus for completing everything
                        else:
                            return 1.0  # Partial credit

            return 0.0

        return [completeness_reward, summary_reward]

    def update_tool_args(self, tool_name: str, tool_args: Dict[str, Any], messages: Any, state: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Update tool arguments based on current state (required by StatefulToolEnv).

        This can be used to inject state information or validate arguments.
        For now, we just pass through the arguments unchanged.

        Args:
            tool_name: Name of the tool being called
            tool_args: Original tool arguments
            messages: Conversation history
            state: Current environment state
            **kwargs: Additional arguments

        Returns:
            Updated tool arguments
        """
        return tool_args

    async def cleanup(self):
        """Clean up sandbox resources."""
        if self.sandbox_id:
            await self.sandbox_provider.cleanup(self.sandbox_id)

    def get_trace(self) -> List[Dict]:
        """Return complete trace of agent actions for verification."""
        return [asdict(log) for log in self.logs]


def load_environment(**kwargs) -> GradingEnv:
    """
    Load the grading environment (entry point for verifiers).

    Args:
        **kwargs: Configuration options

    Returns:
        Configured GradingEnv instance
    """
    return GradingEnv(**kwargs)
