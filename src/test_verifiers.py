"""Test script for verifiers."""

import asyncio
import json
from pathlib import Path
from src.environments.grading_env import GradingEnv
from src.evaluation import (
    CompletenessVerifier,
    AccuracyVerifier,
    PolicyVerifier,
    TrajectoryVerifier,
)


async def run_grading_episode():
    """Run a complete grading episode and return environment."""
    print("Running grading episode...")

    env = GradingEnv(data_dir="./data")
    await env.reset()

    # Grade all submissions
    students = ["student_001", "student_002", "student_003", "student_004"]

    for student_id in students:
        # Read submission
        await env.step({
            "tool": "read_submission",
            "args": {"filename": f"{student_id}_submission.py"}
        })

        # Check deadline
        obs, _, _, _, _ = await env.step({
            "tool": "check_deadline",
            "args": {"student_id": student_id}
        })
        deadline_info = json.loads(obs)

        # Get ground truth for this student
        ground_truth_path = Path("./data/ground_truth_grades.json")
        with open(ground_truth_path) as f:
            ground_truth = json.load(f)

        if student_id in ground_truth:
            truth = ground_truth[student_id]

            # Write feedback with ground truth grades
            await env.step({
                "tool": "write_feedback",
                "args": {
                    "student_id": student_id,
                    "feedback": truth["notes"],
                    "raw_score": truth["raw_score"],
                    "late_penalty": truth["late_penalty"],
                    "final_score": truth["final_score"],
                    "letter_grade": truth["letter_grade"],
                }
            })

    # Generate summary
    await env.step({"tool": "generate_summary", "args": {}})

    await env.cleanup()

    return env


async def test_verifiers():
    """Test all verifiers."""
    print("="*70)
    print("VERIFIER TEST")
    print("="*70)
    print()

    # Run grading episode
    env = await run_grading_episode()
    trace = env.get_trace()

    print(f"Episode completed with {len(trace)} steps")
    print()

    # Test CompletenessVerifier
    print("1. Testing CompletenessVerifier...")
    completeness = CompletenessVerifier(data_dir="./data")
    completeness_result = completeness.verify(trace, env.graded_dir)
    print(f"   Score: {completeness_result['score']:.2f}")
    print(f"   Graded: {completeness_result['num_graded']}/{completeness_result['total_submissions']}")
    print(f"   Summary: {completeness_result['summary_generated']}")
    print(f"   ✓ PASSED" if completeness_result['passed'] else "   ✗ FAILED")
    print()

    # Test AccuracyVerifier
    print("2. Testing AccuracyVerifier...")
    accuracy = AccuracyVerifier(data_dir="./data")
    accuracy_result = accuracy.verify(env.graded_dir)
    print(f"   Accuracy: {accuracy_result['accuracy']:.2%}")
    print(f"   Score Accuracy: {accuracy_result['score_accuracy']:.2%}")
    print(f"   Letter Accuracy: {accuracy_result['letter_accuracy']:.2%}")
    print(f"   Penalty Accuracy: {accuracy_result['penalty_accuracy']:.2%}")
    print(f"   Exact Matches: {accuracy_result['exact_matches']}/{accuracy_result['total_graded']}")
    if accuracy_result['score_errors']:
        print(f"   Score Errors: {len(accuracy_result['score_errors'])}")
    print(f"   ✓ PASSED" if accuracy_result['passed'] else "   ✗ FAILED")
    print()

    # Test PolicyVerifier
    print("3. Testing PolicyVerifier...")
    policy = PolicyVerifier(data_dir="./data")
    policy_result = policy.verify(trace, env.graded_dir)
    print(f"   Score: {policy_result['score']:.2f}")
    print(f"   Penalty Accuracy: {policy_result['penalty_accuracy']:.2%}")
    print(f"   Deadline Check Rate: {policy_result['check_rate']:.2%}")
    print(f"   Correct Penalties: {policy_result['correct_penalties']}")
    if policy_result['incorrect_penalties']:
        print(f"   Incorrect Penalties: {len(policy_result['incorrect_penalties'])}")
    if policy_result['missing_checks']:
        print(f"   Missing Checks: {policy_result['missing_checks']}")
    print(f"   ✓ PASSED" if policy_result['passed'] else "   ✗ FAILED")
    print()

    # Test TrajectoryVerifier
    print("4. Testing TrajectoryVerifier...")
    trajectory = TrajectoryVerifier()
    trajectory_result = trajectory.verify(trace)
    print(f"   Score: {trajectory_result['score']:.2f}")
    print(f"   Total Steps: {trajectory_result['total_steps']}")
    print(f"   Read Before Grade Rate: {trajectory_result['read_before_grade_rate']:.2%}")
    print(f"   Deadline Before Grade Rate: {trajectory_result['deadline_before_grade_rate']:.2%}")
    print(f"   Pattern Checks: {sum(trajectory_result['pattern_checks'].values())}/{len(trajectory_result['pattern_checks'])}")
    if trajectory_result['violations']:
        print(f"   Violations: {len(trajectory_result['violations'])}")
        for v in trajectory_result['violations'][:3]:  # Show first 3
            print(f"     - {v['issue']}")
    print(f"   ✓ PASSED" if trajectory_result['passed'] else "   ✗ FAILED")
    print()

    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    all_passed = all([
        completeness_result['passed'],
        accuracy_result['passed'],
        policy_result['passed'],
        trajectory_result['passed'],
    ])

    scores = {
        "Completeness": completeness_result['score'],
        "Accuracy": accuracy_result['accuracy'],
        "Policy": policy_result['score'],
        "Trajectory": trajectory_result['score'],
    }

    for name, score in scores.items():
        print(f"{name:15} {score:.2%}")

    overall_score = sum(scores.values()) / len(scores)
    print(f"\n{'Overall':15} {overall_score:.2%}")
    print()

    if all_passed and overall_score >= 0.8:
        print("✓ ALL VERIFIERS PASSED!")
        return 0
    else:
        print("⚠️  Some verifiers failed or scores below threshold")
        return 1


async def main():
    """Run verifier tests."""
    try:
        return await test_verifiers()
    except Exception as e:
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    exit(exit_code)
