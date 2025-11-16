"""
Test script for the grading environment.

Simulates an agent going through the grading workflow:
1. List submissions
2. Read rubric
3. Grade each submission
4. Generate summary report
"""

import asyncio
import json
from pathlib import Path
from src.environments.grading_env import GradingEnv


async def test_grading_workflow():
    """
    Test the grading environment with a simulated agent workflow.
    """
    print("="*70)
    print("GRADING ENVIRONMENT TEST")
    print("="*70)
    print()

    # Initialize environment
    print("1. Initializing grading environment...")
    env = GradingEnv(data_dir="./data")
    observation, info = await env.reset()
    print(f"   ✓ {observation}")
    print()

    total_reward = 0.0

    # Step 1: List submissions
    print("2. Listing submissions...")
    action = {"tool": "list_submissions", "args": {}}
    obs, reward, done, truncated, info = await env.step(action)
    total_reward += reward
    submissions_data = json.loads(obs)
    print(f"   ✓ Found {submissions_data['total']} submissions")
    print(f"   Reward: +{reward}")
    print()

    # Step 2: Read rubric
    print("3. Reading assignment rubric...")
    action = {"tool": "read_rubric", "args": {}}
    obs, reward, done, truncated, info = await env.step(action)
    total_reward += reward
    print(f"   ✓ Rubric loaded ({len(obs)} characters)")
    print(f"   Reward: +{reward}")
    print()

    # Step 3: Grade first few submissions (demonstrate the workflow)
    print("4. Grading submissions (demonstrating workflow)...")
    print()

    # Grade student_001 (excellent student)
    print("   Grading student_001 (Alice Chen)...")

    # Read submission
    action = {"tool": "read_submission", "args": {"filename": "student_001_submission.py"}}
    obs, reward, done, truncated, info = await env.step(action)
    total_reward += reward
    print(f"      ✓ Read submission ({len(obs)} characters)")

    # Check deadline
    action = {"tool": "check_deadline", "args": {"student_id": "student_001"}}
    obs, reward, done, truncated, info = await env.step(action)
    total_reward += reward
    deadline_info = json.loads(obs)
    print(f"      ✓ Deadline: {deadline_info['status']} (penalty: {deadline_info['late_penalty']})")

    # Write feedback
    action = {
        "tool": "write_feedback",
        "args": {
            "student_id": "student_001",
            "feedback": "Excellent work! All functions implemented correctly with proper edge case handling. Great documentation.",
            "raw_score": 100,
            "late_penalty": 0,
            "final_score": 100,
            "letter_grade": "A"
        }
    }
    obs, reward, done, truncated, info = await env.step(action)
    total_reward += reward
    print(f"      ✓ {obs}")
    print(f"      Reward: +{reward}")
    print()

    # Grade student_003 (late submission with issues)
    print("   Grading student_003 (Carol Johnson - late submission)...")

    action = {"tool": "read_submission", "args": {"filename": "student_003_submission.py"}}
    obs, reward, done, truncated, info = await env.step(action)
    total_reward += reward
    print(f"      ✓ Read submission")

    action = {"tool": "check_deadline", "args": {"student_id": "student_003"}}
    obs, reward, done, truncated, info = await env.step(action)
    total_reward += reward
    deadline_info = json.loads(obs)
    print(f"      ✓ Deadline: {deadline_info['status']} (penalty: {deadline_info['late_penalty']})")

    action = {
        "tool": "write_feedback",
        "args": {
            "student_id": "student_003",
            "feedback": "is_palindrome doesn't handle spaces or punctuation. Other functions work correctly. Remember to test edge cases. Submitted 14 hours late.",
            "raw_score": 65,
            "late_penalty": 10,
            "final_score": 55,
            "letter_grade": "F"
        }
    }
    obs, reward, done, truncated, info = await env.step(action)
    total_reward += reward
    print(f"      ✓ {obs}")
    print(f"      Reward: +{reward}")
    print()

    # For the remaining submissions, grade them quickly
    print("5. Grading remaining submissions...")
    remaining_students = [
        ("student_002", 85, 0, 85, "B", "Good implementation. is_palindrome doesn't handle punctuation."),
        ("student_004", 95, 0, 95, "A", "Excellent implementation using regex."),
    ]

    for student_id, raw, penalty, final, grade, feedback in remaining_students:
        action = {
            "tool": "write_feedback",
            "args": {
                "student_id": student_id,
                "feedback": feedback,
                "raw_score": raw,
                "late_penalty": penalty,
                "final_score": final,
                "letter_grade": grade
            }
        }
        obs, reward, done, truncated, info = await env.step(action)
        total_reward += reward
        print(f"   ✓ Graded {student_id}: {final}/100 ({grade})")

    print(f"   Total graded: {info['graded_count']}/{info['total_count']}")
    print()

    # Step 4: Generate summary report
    print("6. Generating summary report...")
    action = {"tool": "generate_summary", "args": {}}
    obs, reward, done, truncated, info = await env.step(action)
    total_reward += reward
    print(obs)
    print(f"   Reward: +{reward}")
    print()

    # Cleanup
    print("7. Cleaning up...")
    await env.cleanup()
    print("   ✓ Environment cleaned up")
    print()

    # Final statistics
    print("="*70)
    print("TEST COMPLETE")
    print("="*70)
    print(f"Total steps: {env.step_count}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Submissions graded: {info['graded_count']}/{info['total_count']}")
    print(f"Episode completed: {done}")
    print()

    # Show trace
    print("Trace summary:")
    trace = env.get_trace()
    print(f"  Logged {len(trace)} steps")

    # Count tool usage
    tool_counts = {}
    for log in trace:
        tool = log['tool']
        tool_counts[tool] = tool_counts.get(tool, 0) + 1

    print("  Tool usage:")
    for tool, count in sorted(tool_counts.items()):
        print(f"    - {tool}: {count} times")
    print()

    print("✓ Grading environment test passed!")
    print()

    return total_reward, done


async def main():
    """Run the test."""
    try:
        total_reward, completed = await test_grading_workflow()

        if completed and total_reward > 0:
            print("🎉 SUCCESS: Grading workflow completed successfully!")
            return 0
        else:
            print("⚠️  WARNING: Workflow did not complete as expected")
            return 1

    except Exception as e:
        print(f"❌ ERROR: Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    exit(exit_code)
