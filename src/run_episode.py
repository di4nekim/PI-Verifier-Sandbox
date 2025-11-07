# run_episode.py
import json
from src.environments.grc_test_env import GRCMinimalEnv

def run_trajectory(actions):
    env = GRCMinimalEnv(seed=123)
    obs, info = env.reset(seed=123)

    for a in actions:
        obs, reward, done, truncated, step_info = env.step(a)
        if done or truncated:
            break

    trace = env.get_trace()
    return trace

if __name__ == "__main__":
    # --- SUCCESSFUL PATH (should score 1.0) ---
    success_actions = [
        {"type": "create_control", "key": "SOX-001"},
        {"type": "schedule_test", "freq": "quarterly"},
        {"type": "attach_evidence", "name": "test_results.pdf"},
        {"type": "submit_result", "result": "pass"},
    ]
    trace = run_trajectory(success_actions)
    print("=== SUCCESSFUL TRAJECTORY ===")
    print(json.dumps(trace, indent=2))

    # --- FAILURE PATH (complete workflow but result is fail) ---
    fail_actions = [
        {"type": "create_control", "key": "SOX-002"},
        {"type": "schedule_test", "freq": "monthly"},
        {"type": "attach_evidence", "name": "evidence.doc"},
        {"type": "submit_result", "result": "fail"},
    ]
    trace2 = run_trajectory(fail_actions)
    print("\n=== FAILURE TRAJECTORY ===")
    print(json.dumps(trace2, indent=2))
