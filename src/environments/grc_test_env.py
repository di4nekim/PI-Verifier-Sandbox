# grc_min_env.py
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass, asdict

@dataclass
class StepLog:
    step: int
    state_before: str
    action: dict
    state_after: str
    result: str
    message: str
    reward: float
    done: bool

class GRCMinimalEnv(gym.Env):
    """
    A minimal, deterministic, single-episode GRC environment that models:
      dashboard -> control_created -> test_scheduled -> evidence_attached -> result_submitted

    Actions are dicts with {"type": <string>, **params}
      - {"type": "create_control", "key": "..."}
      - {"type": "schedule_test", "freq": "quarterly"}
      - {"type": "attach_evidence", "name": "..."}
      - {"type": "submit_result", "result": "pass"|"fail"}

    Rewards:
      - Shaping: 0.25 for each correct step in order
      - Final bonus: +0.5 if final result == "pass" and was reached legally
    """

    metadata = {"render_modes": []}

    def __init__(self, seed: int | None = 0):
        super().__init__()
        # Simple state machine
        self._states = [
            "dashboard",
            "control_created",
            "test_scheduled",
            "evidence_attached",
            "result_submitted",
        ]
        self.state = "dashboard"
        self.step_count = 0
        self.episode_done = False

        # Observation: just the current state name
        self.observation_space = spaces.Dict(
            {"view": spaces.Text(min_length=1, max_length=64)}
        )
        # Action space (not enforced here; we validate logically instead)
        self.action_space = spaces.Dict(
            {
                "type": spaces.Text(min_length=2, max_length=32),
                "key": spaces.Text(min_length=0, max_length=64),
                "freq": spaces.Text(min_length=0, max_length=32),
                "name": spaces.Text(min_length=0, max_length=64),
                "result": spaces.Text(min_length=0, max_length=16),
            }
        )

        self.logs: list[StepLog] = []
        self.created_key = None
        self.freq = None
        self.evidence_name = None
        self.final_result = None

    def reset(self, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self.state = "dashboard"
        self.step_count = 0
        self.episode_done = False
        self.logs.clear()
        self.created_key = None
        self.freq = None
        self.evidence_name = None
        self.final_result = None
        obs = {"view": self.state}
        info = {"message": "Environment reset to dashboard"}
        return obs, info

    # Helper: transition guard + reward shaping
    def _apply_action(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        self.step_count += 1
        state_before = self.state
        a_type = (action.get("type") or "").lower()
        msg = ""
        shaped = 0.0
        done = False
        truncated = False
        result = "noop"

        if self.episode_done:
            msg = "Episode already finished."
            done = True
            return {"view": self.state}, 0.0, done, truncated, {"message": msg, "result": "finished"}

        # State machine
        if self.state == "dashboard":
            if a_type == "create_control" and action.get("key"):
                self.created_key = action["key"]
                self.state = "control_created"
                shaped = 0.25
                msg = f"Control '{self.created_key}' created."
                result = "control_created"
            else:
                msg = "Expected create_control with 'key'."
                result = "invalid"

        elif self.state == "control_created":
            if a_type == "schedule_test" and action.get("freq") in {"weekly","monthly","quarterly"}:
                self.freq = action["freq"]
                self.state = "test_scheduled"
                shaped = 0.25
                msg = f"Test scheduled with frequency '{self.freq}'."
                result = "test_scheduled"
            else:
                msg = "Expected schedule_test with freq in {weekly, monthly, quarterly}."
                result = "invalid"

        elif self.state == "test_scheduled":
            if a_type == "attach_evidence" and action.get("name"):
                self.evidence_name = action["name"]
                self.state = "evidence_attached"
                shaped = 0.25
                msg = f"Evidence '{self.evidence_name}' attached."
                result = "evidence_attached"
            else:
                msg = "Expected attach_evidence with 'name'."
                result = "invalid"

        elif self.state == "evidence_attached":
            if a_type == "submit_result" and action.get("result") in {"pass","fail"}:
                self.final_result = action["result"]
                self.state = "result_submitted"
                # Final bonus only if pass
                shaped = 0.25 + (0.5 if self.final_result == "pass" else 0.0)
                msg = f"Result submitted: {self.final_result}."
                result = "result_submitted"
                done = True
                self.episode_done = True
            else:
                msg = "Expected submit_result with result in {pass, fail}."
                result = "invalid"

        else:  # "result_submitted"
            msg = "Episode is complete."
            done = True
            result = "finished"
            self.episode_done = True

        # Log the step for verifiers
        step_log = StepLog(
            step=self.step_count,
            state_before=state_before,
            action=action,
            state_after=self.state,
            result=result,
            message=msg,
            reward=shaped,
            done=done,
        )
        self.logs.append(step_log)

        info = {
            "message": msg,
            "result": result,
            "obs_min": {"view": self.state},
            "trace_len": len(self.logs),
        }
        return {"view": self.state}, shaped, done, truncated, info

    def step(self, action: dict):
        return self._apply_action(action)

    def get_trace(self) -> list[dict]:
        """Return a JSON-serializable trace for external verifiers."""
        return [asdict(r) for r in self.logs]
