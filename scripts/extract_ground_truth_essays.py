"""
Extract ground truth grades from graded essay rubrics.

This script parses the graded essay files in data/rubrics/ and extracts
the numerical scores and detailed grading information to create a ground
truth JSON file for verification.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, Any


def parse_graded_essay(content: str, student_name: str) -> Dict[str, Any]:
    """
    Parse a graded essay file and extract all grading information.

    Args:
        content: The full text content of the graded essay
        student_name: The student's name

    Returns:
        Dictionary containing all extracted grading data
    """
    result = {
        "student_name": student_name,
        "numerical_mark": None,
        "class_band": None,
        "turned_in_on_time": None,
        "criteria_ratings": {},
        "criteria_scores": {},
        "weighted_average": None,
    }

    # Extract numerical mark
    mark_match = re.search(r'Numerical mark:\s*(\d+)/100', content)
    if mark_match:
        result["numerical_mark"] = int(mark_match.group(1))

    # Extract class band
    band_match = re.search(r'Class band:\s*([^\n]+?)(?:\n|$)', content)
    if band_match:
        result["class_band"] = band_match.group(1).strip()

    # Extract turned in on time
    turned_in_match = re.search(r'Turned in-by.*?-\s*([YN])', content)
    if turned_in_match:
        result["turned_in_on_time"] = turned_in_match.group(1) == 'Y'

    # Extract criteria ratings
    criteria_patterns = {
        "understanding": r'A\.\s*Understanding.*?Rating:\s*([^\s]+)',
        "interpretive_depth": r'B\.\s*Interpretive depth.*?Rating:\s*([^\s]+)',
        "use_of_primary_texts": r'C\.\s*Use of primary texts.*?Rating:\s*([^\s]+)',
        "focus_on_task": r'D\.\s*Focus.*?Rating:\s*([^\s]+)',
        "structure": r'E\.\s*Structure.*?Rating:\s*([^\s]+)',
        "clarity": r'F\.\s*Clarity.*?Rating:\s*([^\s]+)',
        "referencing": r'G\.\s*Referencing.*?Rating:\s*([^\s]+)',
    }

    for key, pattern in criteria_patterns.items():
        match = re.search(pattern, content, re.IGNORECASE | re.DOTALL)
        if match:
            result["criteria_ratings"][key] = match.group(1).strip()

    # Extract criteria scores from calculation notes
    calc_section = re.search(r'Calculation Notes:(.*?)(?=\\n\\n|$)', content, re.DOTALL)
    if calc_section:
        calc_text = calc_section.group(1)
        score_patterns = {
            "understanding": r'Criterion A.*?:\s*(\d+)',
            "interpretive_depth": r'Criterion B.*?:\s*(\d+)',
            "use_of_primary_texts": r'Criterion C.*?:\s*(\d+)',
            "focus_on_task": r'Criterion D.*?:\s*(\d+)',
            "structure": r'Criterion E.*?:\s*(\d+)',
            "clarity": r'Criterion F.*?:\s*(\d+)',
            "referencing": r'Criterion G.*?:\s*(\d+)',
        }

        for key, pattern in score_patterns.items():
            match = re.search(pattern, calc_text, re.IGNORECASE)
            if match:
                result["criteria_scores"][key] = int(match.group(1))

    # Extract weighted average
    weighted_match = re.search(r'Weighted average:\s*(\d+)/100', content)
    if weighted_match:
        result["weighted_average"] = int(weighted_match.group(1))

    return result


def main():
    """Extract ground truth from all graded essays."""
    # Paths
    rubrics_dir = Path("data/rubrics")
    output_file = Path("data/ground_truth_essay_grades.json")

    if not rubrics_dir.exists():
        print(f"Error: {rubrics_dir} does not exist")
        return

    ground_truth = {}

    # Process each graded essay
    for rubric_file in sorted(rubrics_dir.glob("*.txt")):
        # Extract student name from filename
        # Format: "Name's Graded Essay.txt" or "Name's Graded Work.txt"
        # Note: Files may use curly apostrophe (') or straight apostrophe (')
        filename = rubric_file.stem

        # Use regex to extract name before any variant of "'s Graded"
        # This handles both straight (') and curly (', U+2019) apostrophes
        match = re.match(r"^(.+?)[\u2019']s\s+Graded", filename)
        if match:
            student_name = match.group(1).strip()
        else:
            # Fallback: use the whole filename
            student_name = filename

        print(f"Processing {student_name}...")

        with open(rubric_file, 'r', encoding='utf-8') as f:
            content = f.read()

        student_data = parse_graded_essay(content, student_name)
        # Use just the student name (lowercase) as the key, not the full filename
        ground_truth[student_name.lower()] = student_data

    # Write to JSON file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(ground_truth, f, indent=2, ensure_ascii=False)

    print(f"\\nExtracted ground truth for {len(ground_truth)} students")
    print(f"Written to: {output_file}")

    # Print summary
    print("\\nSummary:")
    for student, data in sorted(ground_truth.items()):
        mark = data.get('numerical_mark', 'N/A')
        band = data.get('class_band', 'N/A')
        print(f"  {data['student_name']}: {mark}/100 ({band})")


if __name__ == "__main__":
    main()
