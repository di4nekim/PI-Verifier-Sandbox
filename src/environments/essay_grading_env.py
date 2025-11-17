"""
Essay Grading Environment for Educational Task Automation

A long-horizon essay grading task environment using Prime Intellect Verifiers.
Supports both Prime Intellect Cloud sandboxes and local Docker execution.

This environment is adapted for grading philosophy essays about Nietzsche's
distinction between noble and slave moralities.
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
class EssayGradingState:
    """Tracks the state of the essay grading session."""
    essays_graded: List[str]  # List of student names that have been graded
    total_essays: int
    summary_generated: bool
    current_phase: str  # "browsing", "grading", "reporting", "completed"


class EssayGradingEnv(vf.StatefulToolEnv):
    """
    Educational essay grading environment with sandbox abstraction.

    Agent workflow:
    1. List essay submissions in the folder
    2. For each submission:
       - Read the essay file
       - Check deadline status
       - Grade the essay using AI (JudgeRubric)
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
        Initialize the essay grading environment.

        Args:
            sandbox_provider: Sandbox backend (Prime or Docker). If None, creates default.
            data_dir: Path to directory containing submissions and prompt
            seed: Random seed for reproducibility
            **kwargs: Additional arguments passed to parent class
        """
        # Load ground truth grades for verifier evaluation
        ground_truth_path = Path(data_dir) / "ground_truth_essay_grades.json"
        with open(ground_truth_path) as f:
            ground_truth_grades = json.load(f)

        # Create a Hugging Face dataset with one task
        dataset = Dataset.from_dict({
            "prompt": [
                [{"role": "user", "content": "Grade all student essay submissions and save feedback files, then generate a summary report. For each student, use the grade_and_save_essay tool which automatically grades and saves the feedback. Then call generate_summary at the end."}]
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
        self.prompt_path = self.data_dir / "Prompt.txt"

        # Ensure graded directory exists
        self.graded_dir.mkdir(exist_ok=True)

        # Count total submissions
        total_essays = len(list(self.submissions_dir.glob("Essay by *.txt")))

        # Initialize state (will be reset properly in reset())
        self.state = EssayGradingState(
            essays_graded=[],
            total_essays=total_essays,
            summary_generated=False,
            current_phase="browsing",
        )
        self.sandbox_id: Optional[str] = None

        # Define tools first
        tools = self._create_tools()

        # Initialize JudgeRubric for LLM-based essay evaluation
        # Use Prime Intellect API endpoint with custom client
        from openai import AsyncOpenAI
        import os

        judge_client = AsyncOpenAI(
            api_key=os.getenv("PRIME_API_KEY"),
            base_url="https://api.pinference.ai/api/v1"
        )

        self.judge = vf.JudgeRubric(
            judge_client=judge_client,
            judge_prompt=self._create_judge_prompt(),
            judge_model="openai/gpt-4o-mini"  # Prime Intellect model format
        )

        # Initialize parent with tools
        super().__init__(dataset=dataset, tools=tools, **kwargs)

        # Expose judge to reward functions via class_objects
        self.class_objects = {
            "judge": self.judge,
        }

        # Create RubricGroup with trajectory and accuracy rubrics
        self.rubric = self._create_rubric_group()

    def _create_judge_prompt(self) -> str:
        """
        Create the prompt for JudgeRubric to evaluate student essays.

        JudgeRubric expects placeholders: {{question}}, {{answer}}, {{response}}
        - question: The grading task/question
        - answer: Not used for this grading task (empty)
        - response: The student's essay to be graded

        Returns:
            Detailed grading instructions for the LLM judge with required placeholders
        """
        return """You are a philosophy teacher at a university grading essays on Nietzsche's distinction between 'noble' and 'slave' moralities.

ESSAY TASK:
Students must write a 1,000-word interpretive essay explaining Nietzsche's position. The goal is interpretive, not evaluative - they should explain what Nietzsche thinks, not assess whether he's right. They must reference primary texts and engage with interpretive complexity and ambiguity.

GRADING CRITERIA (Total 100 points):

A. Understanding of Nietzsche's position (20%)
- Clear grasp of master vs slave morality distinction
- Identification of key concepts (pathos of distance, ressentiment, value inversion)
- Psychological and historical dimensions

B. Interpretive depth and handling of ambiguity (25%)
- Engagement with competing interpretations
- Recognition of textual ambiguity
- Defense of chosen interpretation with evidence
- THIS IS THE MOST WEIGHTED CRITERION

C. Use of primary texts (20%)
- Direct quotations from Nietzsche's works
- Specific citations (e.g., GM I, §10)
- Close textual analysis
- Not just paraphrasing

D. Focus on interpretive task (10%)
- Maintains interpretive focus
- Avoids inappropriate evaluation
- Explains Nietzsche's view, doesn't critique it

E. Structure and organisation (10%)
- Clear logical progression
- Well-organized paragraphs
- Appropriate length

F. Clarity of writing and presentation (10%)
- University-level philosophical vocabulary
- Nuanced expression
- Professional presentation

G. Referencing and academic practice (5%)
- Proper citations
- Bibliography
- Academic standards

RATING SCALE FOR EACH CRITERION:
- E (Excellent): 90-100
- VG (Very Good): 80-89
- G (Good): 70-79
- A (Adequate): 60-69
- W (Weak): 50-59
- VW (Very Weak): Below 50

You may use combinations like "E/VG" or "G/A" for borderline cases.

CLASS BANDS (UK university system):
- First Class (1st): 70-100 (High 1st: 82-100, Mid 1st: 78-81, Low 1st: 70-77)
- Upper Second (2.1): 62-69 (High 2.1: 68-69, Mid 2.1: 65-67, Low 2.1: 62-64)
- Lower Second (2.2): 52-61 (High 2.2: 58-61, Mid 2.2: 55-57, Low 2.2: 52-54)
- Third (3rd): 42-51
- Fail: Below 42

GRADING TASK:
{question}

STUDENT ESSAY TO GRADE:
{response}

Analyze the essay and return ONLY a valid JSON object with:
{{
  "numerical_mark": <integer 0-100>,
  "class_band": "<e.g., 'First Class (High 1st)'>",
  "criteria_ratings": {{
    "understanding": "<E/VG/G/A/W/VW or combinations>",
    "interpretive_depth": "<rating>",
    "use_of_primary_texts": "<rating>",
    "focus_on_task": "<rating>",
    "structure": "<rating>",
    "clarity": "<rating>",
    "referencing": "<rating>"
  }},
  "criteria_scores": {{
    "understanding": <integer score out of 100 for this criterion>,
    "interpretive_depth": <integer>,
    "use_of_primary_texts": <integer>,
    "focus_on_task": <integer>,
    "structure": <integer>,
    "clarity": <integer>,
    "referencing": <integer>
  }},
  "strengths": ["<bullet point 1>", "<bullet point 2>", ...],
  "areas_for_development": ["<point 1>", "<point 2>", ...],
  "priorities_for_next_essay": ["<priority 1>", "<priority 2>", ...],
  "detailed_feedback": "<comprehensive qualitative feedback explaining the strengths, weaknesses, and specific issues with the essay>"
}}

Be thorough, fair, and provide constructive feedback that helps students improve. Return ONLY valid JSON, no markdown formatting."""

    def _create_tools(self):
        """Create the tools available to the agent."""

        async def list_essays() -> str:
            """
            List all ungraded essay submissions in the submissions folder.

            Returns:
                JSON string containing list of ungraded essays with metadata
            """
            # Ensure sandbox is initialized
            if self.sandbox_id is None:
                return json.dumps({"error": "Sandbox not initialized. Call reset() first."})

            # List files in sandbox
            result = await self.sandbox_provider.execute(
                self.sandbox_id,
                "ls -1 /workspace/submissions/*.txt 2>/dev/null | grep 'Essay by' || echo ''"
            )

            essays = []
            if result.strip():
                filenames = [line.strip().split('/')[-1] for line in result.strip().split('\n') if line.strip()]
                for filename in sorted(filenames):
                    # Extract student name from "Essay by Name.txt"
                    student_name = filename.replace("Essay by ", "").replace(".txt", "")

                    # Check if already graded
                    graded = student_name.lower() in [s.lower() for s in self.state.essays_graded]

                    essays.append({
                        "student_name": student_name,
                        "filename": filename,
                        "graded": graded,
                    })

            return json.dumps({
                "total": len(essays),
                "graded": len(self.state.essays_graded),
                "remaining": len(essays) - len(self.state.essays_graded),
                "essays": essays,
            }, indent=2)

        async def read_essay(filename: str) -> str:
            """
            Read a student's essay submission file.

            Args:
                filename: Name of the essay file (e.g., "Essay by Amola.txt")

            Returns:
                Contents of the essay file
            """
            try:
                content = await self.sandbox_provider.read_file(
                    self.sandbox_id,
                    f"/workspace/submissions/{filename}"
                )
                return content
            except Exception as e:
                return f"Error: File '{filename}' not found - {str(e)}"

        async def read_prompt() -> str:
            """
            Read the essay assignment prompt and grading instructions.

            Returns:
                Contents of the prompt file
            """
            return await self.sandbox_provider.read_file(
                self.sandbox_id,
                "/workspace/Prompt.txt"
            )

        async def grade_essay(student_name: str, filename: str) -> str:
            """
            Use AI to grade a student's essay and return structured evaluation.

            This tool uses an LLM judge to analyze the essay against the philosophy
            department's grading criteria.

            Args:
                student_name: Student name (e.g., "Amola")
                filename: Name of the essay file (e.g., "Essay by Amola.txt")

            Returns:
                JSON string with grading details including scores and feedback
            """
            try:
                # Read the student's essay
                essay_content = await self.sandbox_provider.read_file(
                    self.sandbox_id,
                    f"/workspace/submissions/{filename}"
                )

                # Read the prompt/assignment instructions
                prompt_content = await self.sandbox_provider.read_file(
                    self.sandbox_id,
                    "/workspace/Prompt.txt"
                )

                # Call JudgeRubric to evaluate the essay
                # JudgeRubric expects:
                # - prompt: The grading task/question (becomes {question} in judge_prompt)
                # - completion: The student's response (becomes {response} in judge_prompt)
                # - answer: Expected answer (empty for grading tasks)
                # - state: Caching state

                grading_task = f"""Grade this student's essay on Nietzsche's noble vs slave moralities.

ASSIGNMENT INSTRUCTIONS:
{prompt_content}

Student: {student_name}"""

                # The essay content is what we're evaluating (the "response")
                state = {}  # Empty state for caching
                judgment = await self.judge.judge(
                    prompt=grading_task,
                    completion=essay_content,  # The essay is the "completion" to be judged
                    answer="",  # Not used for grading
                    state=state
                )

                # Parse the judgment (should be JSON)
                # Clean up the response - remove markdown code blocks if present
                cleaned_judgment = judgment.strip()

                # Remove markdown code block markers
                if cleaned_judgment.startswith("```json"):
                    cleaned_judgment = cleaned_judgment[7:]
                elif cleaned_judgment.startswith("```"):
                    cleaned_judgment = cleaned_judgment[3:]

                if cleaned_judgment.endswith("```"):
                    cleaned_judgment = cleaned_judgment[:-3]

                # Strip again after removing markers
                cleaned_judgment = cleaned_judgment.strip()

                # Try to find JSON object boundaries if there's extra text
                if cleaned_judgment and not cleaned_judgment.startswith("{"):
                    # Look for the first { to start of JSON
                    start_idx = cleaned_judgment.find("{")
                    if start_idx != -1:
                        cleaned_judgment = cleaned_judgment[start_idx:]

                if cleaned_judgment and not cleaned_judgment.endswith("}"):
                    # Look for the last } to end of JSON
                    end_idx = cleaned_judgment.rfind("}")
                    if end_idx != -1:
                        cleaned_judgment = cleaned_judgment[:end_idx + 1]

                try:
                    grading_result = json.loads(cleaned_judgment)
                    return json.dumps({
                        "student_name": student_name,
                        "filename": filename,
                        "grading_complete": True,
                        **grading_result
                    }, indent=2)
                except json.JSONDecodeError as e:
                    # If judge doesn't return valid JSON, return raw response for debugging
                    print(f"ERROR: Failed to parse JSON from judge")
                    print(f"Raw judgment (first 500 chars): {judgment[:500]}")
                    print(f"Cleaned judgment (first 500 chars): {cleaned_judgment[:500]}")
                    print(f"JSON error: {str(e)}")
                    return json.dumps({
                        "student_name": student_name,
                        "filename": filename,
                        "grading_complete": False,
                        "raw_judgment": judgment[:1000],  # Limit size
                        "cleaned_judgment": cleaned_judgment[:1000],
                        "parse_error": str(e),
                        "error": f"Judge did not return valid JSON: {str(e)}"
                    }, indent=2)

            except Exception as e:
                import traceback
                return json.dumps({
                    "error": f"Failed to grade essay: {str(e)}",
                    "error_type": type(e).__name__,
                    "traceback": traceback.format_exc(),
                    "student_name": student_name,
                    "filename": filename
                }, indent=2)

        async def grade_and_save_essay(student_name: str, filename: str) -> str:
            """
            Grade an essay using AI and immediately save the feedback file.

            This is a combined tool that calls grade_essay and write_feedback automatically.

            Args:
                student_name: Student name (e.g., "Amola")
                filename: Name of the essay file (e.g., "Essay by Amola.txt")

            Returns:
                Status message indicating success or failure
            """
            # First, grade the essay
            grade_result_json = await grade_essay(student_name, filename)

            try:
                print(f"{student_name} grade_result_json preview: {grade_result_json[:500] if grade_result_json else 'None'}")

                grade_result = json.loads(grade_result_json)

                # Check if grading was successful
                if "error" in grade_result:
                    return f"Failed to grade {student_name}: {grade_result['error']}"

                # Extract grading data
                numerical_mark = grade_result.get("numerical_mark", 0)
                class_band = grade_result.get("class_band", "Unknown")
                criteria_ratings = grade_result.get("criteria_ratings", {})
                criteria_scores = grade_result.get("criteria_scores", {})
                strengths = grade_result.get("strengths", [])
                areas_for_development = grade_result.get("areas_for_development", [])
                priorities = grade_result.get("priorities_for_next_essay", [])
                detailed_feedback = grade_result.get("detailed_feedback", "")

                # Now write the feedback file
                feedback_filename = f"{student_name}_feedback.txt"

                strengths_text = "\n".join([f"* {s}" for s in strengths])
                development_text = "\n".join([f"* {d}" for d in areas_for_development])
                priorities_text = "\n".join([f"{i+1}. {p}" for i, p in enumerate(priorities)])

                feedback_content = f"""Philosophy Essay Grading Feedback
Student name: {student_name}
Module: PH334 - Nietzsche Module
Graded: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

OVERALL RESULT:
Numerical mark: {numerical_mark}/100
Class band: {class_band}

ASSIGNMENT-SPECIFIC CRITERIA:

A. Understanding of Nietzsche's position (Weight: 20%)
   Rating: {criteria_ratings.get('understanding', 'N/A')}
   Score: {criteria_scores.get('understanding', 'N/A')}

B. Interpretive depth and handling of ambiguity (Weight: 25%)
   Rating: {criteria_ratings.get('interpretive_depth', 'N/A')}
   Score: {criteria_scores.get('interpretive_depth', 'N/A')}

C. Use of primary texts (Weight: 20%)
   Rating: {criteria_ratings.get('use_of_primary_texts', 'N/A')}
   Score: {criteria_scores.get('use_of_primary_texts', 'N/A')}

D. Focus on interpretive task (Weight: 10%)
   Rating: {criteria_ratings.get('focus_on_task', 'N/A')}
   Score: {criteria_scores.get('focus_on_task', 'N/A')}

E. Structure and organisation (Weight: 10%)
   Rating: {criteria_ratings.get('structure', 'N/A')}
   Score: {criteria_scores.get('structure', 'N/A')}

F. Clarity of writing and presentation (Weight: 10%)
   Rating: {criteria_ratings.get('clarity', 'N/A')}
   Score: {criteria_scores.get('clarity', 'N/A')}

G. Referencing and academic practice (Weight: 5%)
   Rating: {criteria_ratings.get('referencing', 'N/A')}
   Score: {criteria_scores.get('referencing', 'N/A')}

QUALITATIVE FEEDBACK:

Strengths:
{strengths_text}

Areas for Development:
{development_text}

Priorities for Next Essay:
{priorities_text}

DETAILED FEEDBACK:
{detailed_feedback}
"""

                # Write to sandbox
                await self.sandbox_provider.write_file(
                    self.sandbox_id,
                    f"/workspace/graded/{feedback_filename}",
                    feedback_content
                )

                # Mark as graded
                if student_name not in self.state.essays_graded:
                    self.state.essays_graded.append(student_name)

                return f"Successfully graded and saved feedback for {student_name}. Grade: {numerical_mark}/100 ({class_band})"

            except Exception as e:
                return f"Error processing grade results for {student_name}: {str(e)}"

        async def write_feedback(
            student_name: str,
            numerical_mark: int,
            class_band: str,
            criteria_ratings: str,  # JSON string
            criteria_scores: str,  # JSON string
            strengths: str,  # JSON string
            areas_for_development: str,  # JSON string
            priorities: str,  # JSON string
            detailed_feedback: str
        ) -> str:
            """
            Write graded feedback file for a student.

            Args:
                student_name: Student name (e.g., "Amola")
                numerical_mark: Overall mark (0-100)
                class_band: UK class band (e.g., "First Class (High 1st)")
                criteria_ratings: JSON string of letter ratings for each criterion
                criteria_scores: JSON string of numerical scores for each criterion
                strengths: JSON string list of strengths
                areas_for_development: JSON string list of areas for development
                priorities: JSON string list of priorities for next essay
                detailed_feedback: Comprehensive feedback text

            Returns:
                Success message or error
            """
            try:
                # Parse JSON strings
                ratings = json.loads(criteria_ratings)
                scores = json.loads(criteria_scores)
                strengths_list = json.loads(strengths)
                development_list = json.loads(areas_for_development)
                priorities_list = json.loads(priorities)

                # Create feedback file
                feedback_filename = f"{student_name}_feedback.txt"

                # Format strengths and development areas as bullet points
                strengths_text = "\n".join([f"* {s}" for s in strengths_list])
                development_text = "\n".join([f"* {d}" for d in development_list])
                priorities_text = "\n".join([f"{i+1}. {p}" for i, p in enumerate(priorities_list)])

                feedback_content = f"""Philosophy Essay Grading Feedback
Student name: {student_name}
Module: PH334 - Nietzsche Module
Graded: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

OVERALL RESULT:
Numerical mark: {numerical_mark}/100
Class band: {class_band}

ASSIGNMENT-SPECIFIC CRITERIA:

A. Understanding of Nietzsche's position (Weight: 20%)
   Rating: {ratings.get('understanding', 'N/A')}
   Score: {scores.get('understanding', 'N/A')}

B. Interpretive depth and handling of ambiguity (Weight: 25%)
   Rating: {ratings.get('interpretive_depth', 'N/A')}
   Score: {scores.get('interpretive_depth', 'N/A')}

C. Use of primary texts (Weight: 20%)
   Rating: {ratings.get('use_of_primary_texts', 'N/A')}
   Score: {scores.get('use_of_primary_texts', 'N/A')}

D. Focus on interpretive task (Weight: 10%)
   Rating: {ratings.get('focus_on_task', 'N/A')}
   Score: {scores.get('focus_on_task', 'N/A')}

E. Structure and organisation (Weight: 10%)
   Rating: {ratings.get('structure', 'N/A')}
   Score: {scores.get('structure', 'N/A')}

F. Clarity of writing and presentation (Weight: 10%)
   Rating: {ratings.get('clarity', 'N/A')}
   Score: {scores.get('clarity', 'N/A')}

G. Referencing and academic practice (Weight: 5%)
   Rating: {ratings.get('referencing', 'N/A')}
   Score: {scores.get('referencing', 'N/A')}

QUALITATIVE FEEDBACK:

Strengths:
{strengths_text}

Areas for Development:
{development_text}

Priorities for Next Essay:
{priorities_text}

DETAILED FEEDBACK:
{detailed_feedback}
"""

                # Write to sandbox
                await self.sandbox_provider.write_file(
                    self.sandbox_id,
                    f"/workspace/graded/{feedback_filename}",
                    feedback_content
                )

                # Mark as graded
                if student_name not in self.state.essays_graded:
                    self.state.essays_graded.append(student_name)

                return f"Feedback written to {feedback_filename}. Student {student_name} marked as graded."

            except json.JSONDecodeError as e:
                return f"Error: Failed to parse JSON arguments - {str(e)}"
            except Exception as e:
                return f"Error: Failed to write feedback - {str(e)}"

        async def generate_summary() -> str:
            """
            Generate a summary report of all graded essays.

            Returns:
                Summary statistics and report
            """
            if self.state.summary_generated:
                return "Error: Summary report already generated"

            # List feedback files in sandbox
            result = await self.sandbox_provider.execute(
                self.sandbox_id,
                "ls -1 /workspace/graded/*_feedback.txt 2>/dev/null || echo ''"
            )

            if not result.strip():
                return "Error: No essays have been graded yet"

            graded_files = [line.strip() for line in result.strip().split('\n') if line.strip()]

            # Parse feedback files to extract scores
            scores = []
            grade_distribution = {
                "First Class": 0,
                "Upper Second": 0,
                "Lower Second": 0,
                "Third": 0,
                "Fail": 0
            }

            for feedback_file in graded_files:
                # Read each feedback file from sandbox
                content = await self.sandbox_provider.read_file(
                    self.sandbox_id,
                    feedback_file
                )

                # Extract numerical mark
                for line in content.split('\n'):
                    if line.startswith("Numerical mark:"):
                        score = int(line.split(':')[1].strip().split('/')[0])
                        scores.append(score)

                        # Categorize by class band
                        if score >= 70:
                            grade_distribution["First Class"] += 1
                        elif score >= 62:
                            grade_distribution["Upper Second"] += 1
                        elif score >= 52:
                            grade_distribution["Lower Second"] += 1
                        elif score >= 42:
                            grade_distribution["Third"] += 1
                        else:
                            grade_distribution["Fail"] += 1
                        break

            # Calculate statistics
            avg_score = sum(scores) / len(scores) if scores else 0
            min_score = min(scores) if scores else 0
            max_score = max(scores) if scores else 0

            # Calculate median
            sorted_scores = sorted(scores)
            n = len(sorted_scores)
            if n % 2 == 0:
                median_score = (sorted_scores[n//2-1] + sorted_scores[n//2]) / 2
            else:
                median_score = sorted_scores[n//2]

            # Create summary report
            summary = f"""ESSAY GRADING SUMMARY REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Cohort Size: {len(graded_files)}

OVERVIEW OF PERFORMANCE:
Average Score: {avg_score:.2f}
Median Score: {median_score:.2f}
Highest Score: {max_score}
Lowest Score: {min_score}
Mark Range: {min_score}-{max_score}

GRADE DISTRIBUTION:
First Class (70-100):      {grade_distribution['First Class']} students ({grade_distribution['First Class']/len(graded_files)*100:.1f}%)
Upper Second (62-69):      {grade_distribution['Upper Second']} students ({grade_distribution['Upper Second']/len(graded_files)*100:.1f}%)
Lower Second (52-61):      {grade_distribution['Lower Second']} students ({grade_distribution['Lower Second']/len(graded_files)*100:.1f}%)
Third (42-51):             {grade_distribution['Third']} students ({grade_distribution['Third']/len(graded_files)*100:.1f}%)
Fail (<42):                {grade_distribution['Fail']} students ({grade_distribution['Fail']/len(graded_files)*100:.1f}%)

Note: This is an AI-generated summary for the cohort.
Prepared for: Student Distribution
"""

            # Write summary to sandbox
            await self.sandbox_provider.write_file(
                self.sandbox_id,
                "/workspace/graded/summary_report.txt",
                summary
            )

            self.state.summary_generated = True
            self.state.current_phase = "completed"

            # Copy all graded files from sandbox to local data/graded/ directory
            try:
                # List all files in /workspace/graded/
                result = await self.sandbox_provider.execute(
                    self.sandbox_id,
                    "ls -1 /workspace/graded/*.txt 2>/dev/null || echo ''"
                )

                if result.strip():
                    files_to_copy = [line.strip() for line in result.strip().split('\n') if line.strip()]

                    # Copy each file to local directory
                    for sandbox_file in files_to_copy:
                        try:
                            content = await self.sandbox_provider.read_file(
                                self.sandbox_id,
                                sandbox_file
                            )

                            # Extract filename from path
                            filename = sandbox_file.split('/')[-1]
                            local_path = self.graded_dir / filename

                            # Write to local filesystem
                            with open(local_path, 'w', encoding='utf-8') as f:
                                f.write(content)

                            print(f"INFO: Copied {filename} to {local_path}")
                        except Exception as e:
                            print(f"WARNING: Failed to copy {sandbox_file}: {str(e)}")
                else:
                    print("WARNING: No graded files found in sandbox to copy")
            except Exception as e:
                print(f"WARNING: Error copying graded files to local directory: {str(e)}")

            return f"Summary report generated:\n\n{summary}"

        # Return all tools
        return [
            list_essays,
            read_essay,
            read_prompt,
            grade_and_save_essay,  # Combined: AI-powered grading + auto-save feedback
            grade_essay,  # AI-powered essay grading tool (standalone)
            write_feedback,  # Manual feedback writing (complex signature)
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

        # Count total essays
        total_essays = len(list(self.submissions_dir.glob("Essay by *.txt")))

        # Initialize grading state
        self.state = EssayGradingState(
            essays_graded=[],
            total_essays=total_essays,
            summary_generated=False,
            current_phase="browsing",
        )

        # Create sandbox
        self.sandbox_id = await self.sandbox_provider.create()

        # Upload data files to sandbox
        # Create workspace directory structure
        await self.sandbox_provider.execute(self.sandbox_id, "mkdir -p /workspace/submissions")
        await self.sandbox_provider.execute(self.sandbox_id, "mkdir -p /workspace/graded")

        # Upload prompt
        with open(self.prompt_path) as f:
            prompt_content = f.read()
        await self.sandbox_provider.write_file(self.sandbox_id, "/workspace/Prompt.txt", prompt_content)

        # Upload all student essay submissions
        for essay_file in self.submissions_dir.glob("Essay by *.txt"):
            with open(essay_file, encoding='utf-8') as f:
                content = f.read()
            await self.sandbox_provider.write_file(
                self.sandbox_id,
                f"/workspace/submissions/{essay_file.name}",
                content
            )

        # Store sandbox_id in state for cleanup
        state["sandbox_id"] = self.sandbox_id
        state["grading_state"] = asdict(self.state)

        return state

    def _create_rubric_group(self):
        """
        Create a RubricGroup with trajectory and grading accuracy rubrics.

        Returns:
            RubricGroup containing trajectory tracking and grading accuracy rubrics
        """
        # Trajectory Rubric: Custom rubric to validate complete grading workflow
        # Expected workflow:
        # 1. Graded folder exists (created in setup)
        # 2. Each of 10 essays is graded with valid criteria
        # 3. Summary report is generated

        trajectory_rubric = vf.Rubric()

        def trajectory_reward(prompt, completion, info):
            """
            Reward based on whether agent follows the correct grading trajectory.

            Checks:
            1. List essays called
            2. Graded folder creation (implicit via setup)
            3. Each essay graded correctly (10 students)
            4. Summary report generated

            Returns score from 0.0 to 1.0, scaled to 40% of total
            """
            if not completion or not isinstance(completion, list):
                return 0.0

            score = 0.0

            # Track trajectory steps
            list_essays_called = False
            graded_students = set()
            summary_generated = False

            # Step 1: Check if list_essays was called (0.05 points)
            for msg in completion:
                if isinstance(msg, dict) and msg.get("role") == "tool":
                    content = msg.get("content", "")
                    if '"total":' in content and '"essays":' in content:
                        list_essays_called = True
                        break

            if list_essays_called:
                score += 0.05
                print("TRAJECTORY: ✓ Listed essays")
            else:
                print("TRAJECTORY: ✗ Did not list essays")

            # Step 2: Graded folder (0.05 points) - always created in setup
            score += 0.05
            print("TRAJECTORY: ✓ Graded folder created")

            # Step 3: Check each essay was graded (0.7 points total)
            for msg in completion:
                if isinstance(msg, dict) and msg.get("role") == "tool":
                    content = msg.get("content", "")
                    if "Successfully graded and saved feedback for" in content:
                        # Extract student name
                        for line in content.split('\n'):
                            if "Successfully graded and saved feedback for" in line:
                                try:
                                    student_name = line.split("for ")[1].split(".")[0].strip()
                                    graded_students.add(student_name.lower())
                                except (IndexError, ValueError):
                                    pass

            # Award 0.07 per student graded (max 0.7 for 10 students)
            grading_score = (len(graded_students) / 10) * 0.7
            score += grading_score
            print(f"TRAJECTORY: Graded {len(graded_students)}/10 students ({grading_score:.2f} points)")

            # Step 4: Check summary report generated (0.2 points)
            for msg in completion:
                if isinstance(msg, dict) and msg.get("role") == "tool":
                    content = msg.get("content", "")
                    if "Summary report generated" in content or "ESSAY GRADING SUMMARY REPORT" in content:
                        summary_generated = True
                        break

            if summary_generated:
                score += 0.2
                print("TRAJECTORY: ✓ Summary report generated")
            else:
                print("TRAJECTORY: ✗ Summary report not generated")

            print(f"TRAJECTORY TOTAL: {score:.2f}/1.0 (before 40% scaling)")

            # Scale to 40% of total (multiply by 0.4)
            return score * 0.4

        trajectory_rubric.add_reward_func(trajectory_reward, weight=1.0)

        # Grading Accuracy Rubric: Compares agent's grades to ground truth
        def grading_accuracy_reward(prompt, completion, info):
            """
            Reward based on how close the agent's grades are to ground truth.

            Uses the ground truth grades from info to calculate accuracy.
            Returns a score from 0.0 to 1.0 based on mean absolute error.
            """
            if not completion or not isinstance(completion, list):
                return 0.0

            if not info:
                return 0.0

            # Extract grades from completion messages
            agent_grades = {}
            for msg in completion:
                if isinstance(msg, dict) and msg.get("role") == "tool":
                    content = msg.get("content", "")
                    # Look for grade_and_save_essay success messages
                    if "Successfully graded and saved feedback for" in content:
                        # Extract student name and grade
                        for line in content.split('\n'):
                            if "Successfully graded and saved feedback for" in line and "Grade:" in line:
                                try:
                                    parts = line.split("for ")[1].split(".")
                                    student_name = parts[0].strip()
                                    grade_part = line.split("Grade: ")[1]
                                    numerical_grade = int(grade_part.split("/")[0])
                                    agent_grades[student_name.lower()] = numerical_grade
                                except (IndexError, ValueError):
                                    continue

            if not agent_grades:
                return 0.0

            # Compare with ground truth and print details
            print("\n" + "="*60)
            print("GRADING ACCURACY COMPARISON")
            print("="*60)

            total_error = 0
            count = 0
            comparisons = []

            for student_name, agent_grade in sorted(agent_grades.items()):
                if student_name in info:
                    ground_truth_grade = info[student_name].get("numerical_mark")
                    if ground_truth_grade is not None:
                        # Calculate absolute error
                        error = abs(agent_grade - ground_truth_grade)
                        total_error += error
                        count += 1

                        # Format comparison
                        diff = agent_grade - ground_truth_grade
                        diff_str = f"+{diff}" if diff > 0 else str(diff)
                        comparisons.append({
                            'name': student_name.capitalize(),
                            'judge': agent_grade,
                            'truth': ground_truth_grade,
                            'error': error,
                            'diff': diff_str
                        })

            # Print comparison table
            print(f"{'Student':<12} {'Judge':<8} {'Truth':<8} {'Diff':<8} {'Error':<8}")
            print("-" * 60)
            for comp in comparisons:
                print(f"{comp['name']:<12} {comp['judge']:<8} {comp['truth']:<8} {comp['diff']:<8} {comp['error']:<8}")

            if count == 0:
                print("No matches found between agent grades and ground truth!")
                print("="*60 + "\n")
                return 0.0

            # Calculate mean absolute error
            mae = total_error / count

            print("-" * 60)
            print(f"Mean Absolute Error (MAE): {mae:.2f}")
            print(f"Students graded: {count}/10")

            # Convert MAE to a score (0.0 to 1.0)
            # Perfect match (MAE=0) = 1.0
            # MAE of 20 or more = 0.0
            # Linear scaling in between
            max_acceptable_error = 20.0
            if mae >= max_acceptable_error:
                accuracy_score = 0.0
            else:
                accuracy_score = 1.0 - (mae / max_acceptable_error)

            # Scale to 60% of total
            scaled_score = max(0.0, min(1.0, accuracy_score)) * 0.6

            print(f"Accuracy score: {accuracy_score:.2f}/1.0")
            print(f"Scaled score (60%): {scaled_score:.2f}")
            print("="*60 + "\n")

            return scaled_score

        # Create accuracy rubric with weight 0.6 (60%)
        accuracy_rubric = vf.Rubric(
            funcs=[grading_accuracy_reward],
            weights=[0.6]
        )

        # Create RubricGroup with list of rubrics
        # Trajectory: ~40% (via reward_weights scaling)
        # Accuracy: 60% (via weights parameter)
        rubric_group = vf.RubricGroup([trajectory_rubric, accuracy_rubric])

        return rubric_group

    def update_tool_args(self, tool_name: str, tool_args: Dict[str, Any], messages: Any, state: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Update tool arguments based on current state (required by StatefulToolEnv).
        """
        return tool_args

    async def cleanup(self):
        """Clean up sandbox resources and copy graded files to local directory."""
        if self.sandbox_id:
            # Copy all graded feedback files from sandbox to local directory
            try:
                # List all feedback files in the sandbox
                result = await self.sandbox_provider.execute(
                    self.sandbox_id,
                    "ls -1 /workspace/graded/*.txt 2>/dev/null || echo ''"
                )

                if result.strip():
                    graded_files = [line.strip() for line in result.strip().split('\n') if line.strip()]

                    # Copy each file from sandbox to local data/graded/
                    for graded_file in graded_files:
                        try:
                            content = await self.sandbox_provider.read_file(
                                self.sandbox_id,
                                graded_file
                            )

                            # Extract filename from path
                            filename = graded_file.split('/')[-1]
                            local_path = self.graded_dir / filename

                            # Write to local filesystem
                            with open(local_path, 'w', encoding='utf-8') as f:
                                f.write(content)

                            print(f"Copied {filename} to {local_path}")
                        except Exception as e:
                            print(f"Warning: Failed to copy {graded_file}: {str(e)}")
                else:
                    print("No graded files found in sandbox to copy")
            except Exception as e:
                print(f"Warning: Error copying graded files: {str(e)}")

            # Clean up sandbox
            await self.sandbox_provider.cleanup(self.sandbox_id)


def load_environment(**kwargs) -> EssayGradingEnv:
    """
    Load the essay grading environment (entry point for verifiers).

    Args:
        **kwargs: Configuration options

    Returns:
        Configured EssayGradingEnv instance
    """
    return EssayGradingEnv(**kwargs)
