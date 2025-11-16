# Grading Environment Test Data

This directory contains synthetic student submissions for testing the automated grading environment.

## Structure

```
data/
├── submissions/           # Student submissions (12 files)
│   ├── student_001_submission.py
│   ├── student_002_submission.py
│   └── ...
├── graded/               # Output directory for graded feedback (initially empty)
├── assignment_rubric.txt # Grading criteria and assignment description
├── deadlines.json        # Submission deadlines and timestamps
├── ground_truth_grades.json  # Expected grades for verification
└── README.md            # This file
```

## Assignment

**CS 101 - Assignment 3: String Manipulation Functions**

Students implement three Python functions:
1. `is_palindrome(s: str) -> bool` - Check if string is palindrome
2. `count_vowels(s: str) -> int` - Count vowels in string
3. `reverse_words(s: str) -> str` - Reverse word order

Total points: 100
- Correctness: 60 points
- Code Quality: 25 points
- Documentation: 15 points

## Student Submissions

12 submissions with varying quality levels:

### Excellent (90-100 raw score)
- **student_001** (Alice Chen): 100 points - Perfect implementation
- **student_004** (David Kim): 95 points - Excellent with regex
- **student_008** (Henry Davis): 92 points - Excellent documentation
- **student_011** (Kelly Zhang): 98 points - Nearly perfect

### Good (80-89 raw score)
- **student_002** (Bob Martinez): 85 points - Missing punctuation handling
- **student_006** (Frank Brown): 88 points - Only handles alphabetic
- **student_012** (Luis Garcia): 82 points (72 after late penalty)

### Average (70-79 raw score)
- None in this range after penalties

### Poor (Below 70)
- **student_003** (Carol Johnson): 65 points (55 after late penalty)
- **student_005** (Emma Wilson): 50 points (30 after late penalty)
- **student_007** (Grace Lee): 62 points (52 after late penalty)
- **student_009** (Iris Patel): 45 points
- **student_010** (Jack Robinson): 35 points (5 after late penalty)

## Late Submissions

Late policy:
- Within 24 hours: -10 points
- 24-48 hours: -20 points
- Over 48 hours: -30 points

Students with late submissions:
- **student_003**: 14 hours late (-10)
- **student_005**: 34 hours late (-20)
- **student_007**: 8 hours late (-10)
- **student_010**: 64 hours late (-30)
- **student_012**: 20 hours late (-10)

## Expected Agent Workflow

1. **List submissions** - Discover all 12 student files
2. **For each submission**:
   - Read the submission file
   - Check deadline status
   - Evaluate code against rubric
   - Calculate raw score
   - Apply late penalty if applicable
   - Write feedback file to `graded/` directory
3. **Generate summary report**:
   - Grade distribution
   - Average score
   - Number of late submissions
   - Common issues found

## Ground Truth

The `ground_truth_grades.json` file contains expected grades for each student, useful for:
- Verifying grading accuracy
- Testing the grading environment
- Evaluating agent performance

## Testing the Environment

The grading environment should be able to:
- Access all submission files
- Parse deadline information
- Apply grading rubrics
- Calculate penalties
- Generate individual feedback
- Create aggregate statistics
