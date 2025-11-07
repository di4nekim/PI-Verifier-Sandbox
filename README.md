# Prime Intellect Verifier Test Project

A boilerplate project for testing RL environments with Prime Intellect Verifiers.

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── run_episode.py              # Test script for GRC environment
│   ├── requirements.txt            # Python dependencies
│   └── environments/
│       ├── __init__.py
│       └── grc_test_env.py         # GRC test environment implementation
├── configs/
│   └── example_exp/
│       ├── train.toml               # Trainer configuration
│       ├── orch.toml                # Orchestrator configuration
│       └── infer.toml               # Inference configuration
├── pyproject.toml                   # Project dependencies and metadata
├── DESIGN_CHOICES.md                # Design decisions documentation
└── README.md                        # This file
```

## Setup

### Prerequisites

- Python 3.10+
- `uv` package manager (installed automatically during setup)

### Installation

1. **Install Prime CLI:**

   ```bash
   uv tool install prime
   ```

2. **Install project dependencies:**

   ```bash
   uv sync
   ```

3. **Authenticate with Prime Intellect:**
   ```bash
   export PATH="$HOME/.local/bin:$PATH"
   prime login
   ```

## Design Choices

### Project Structure

- **`src/` layout**: Standard Python package structure for better organization and import clarity
- **Separate environments module**: Environments are isolated in `src/environments/` for modularity
- **Config-based approach**: All RL training parameters are externalized in TOML files for easy experimentation

### Environment Template

The `example_env.py` template provides:

- **`load_environment()` function**: Standard entry point required by Verifiers
- **Flexible base classes**: Support for `SingleTurnEnv`, `MultiTurnEnv`, and `ToolEnv`
- **Configurable arguments**: Environment accepts kwargs for runtime configuration
- **Reward function scaffolding**: Placeholder for rubrics implementation

### Configuration Files

Three separate config files for clear separation of concerns:

1. **`train.toml`**: Model training parameters (learning rate, batch size, optimization)
2. **`orch.toml`**: Environment loading and rollout management
3. **`infer.toml`**: Inference/generation parameters (temperature, sampling)

This separation allows independent tuning of each component.

### Dependency Management

- **`uv` for package management**: Fast, modern Python package manager
- **Minimal dependencies**: Only `verifiers` included; additional deps added as needed
- **Virtual environment**: Automatically managed by `uv sync`

## GRC Test Environment

This project includes a minimal Governance, Risk, and Compliance (GRC) test environment (`GRCMinimalEnv`) that models a simplified control testing workflow. The environment demonstrates a deterministic state machine with reward shaping and trace logging for verifier integration.

### Environment Overview

The `GRCMinimalEnv` is implemented in `src/environments/grc_test_env.py` and extends `gymnasium.Env`. It models a 4-step workflow for creating controls, scheduling tests, attaching evidence, and submitting results.

**Key Characteristics:**

- **Deterministic**: Same actions produce same results
- **Single-episode**: Episodes terminate after result submission
- **State machine**: Strict sequential transitions
- **Reward shaping**: Incremental rewards for correct progression
- **Trace logging**: Complete step-by-step logs for verification

### Environment Structure

#### State Machine

The environment implements a 5-state finite state machine:

```
dashboard → control_created → test_scheduled → evidence_attached → result_submitted
```

**States:**

1. **`dashboard`**: Initial state, awaiting control creation
2. **`control_created`**: Control created, awaiting test scheduling
3. **`test_scheduled`**: Test scheduled, awaiting evidence attachment
4. **`evidence_attached`**: Evidence attached, awaiting result submission
5. **`result_submitted`**: Terminal state, episode complete

#### Observation Space

Observations are simple state representations:

```python
{"view": <state_name>}
```

The `view` field contains the current state name as a string, providing minimal but sufficient information for decision-making.

#### Action Space

Actions are dictionary-based with the following structure:

```python
{
    "type": <action_type>,  # Required: action type string
    "key": <string>,        # Optional: control identifier
    "freq": <string>,       # Optional: test frequency
    "name": <string>,       # Optional: evidence filename
    "result": <string>      # Optional: test result
}
```

**Valid Actions:**

1. **`create_control`**

   - Required: `"key"` parameter (control identifier)
   - Valid in state: `dashboard`
   - Transitions to: `control_created`

2. **`schedule_test`**

   - Required: `"freq"` parameter (must be `"weekly"`, `"monthly"`, or `"quarterly"`)
   - Valid in state: `control_created`
   - Transitions to: `test_scheduled`

3. **`attach_evidence`**

   - Required: `"name"` parameter (evidence filename)
   - Valid in state: `test_scheduled`
   - Transitions to: `evidence_attached`

4. **`submit_result`**
   - Required: `"result"` parameter (must be `"pass"` or `"fail"`)
   - Valid in state: `evidence_attached`
   - Transitions to: `result_submitted` (terminal)

Invalid actions (wrong type, missing parameters, or executed out of sequence) are rejected with zero reward and an error message, but do not terminate the episode.

### Task Trajectory

A complete task trajectory consists of exactly 4 sequential actions following the state machine transitions:

**Successful Trajectory:**

1. Create a control with a unique key
2. Schedule a test with valid frequency
3. Attach evidence with a filename
4. Submit result as "pass" or "fail"

**Example Successful Path:**

```python
[
    {"type": "create_control", "key": "SOX-001"},
    {"type": "schedule_test", "freq": "quarterly"},
    {"type": "attach_evidence", "name": "test_results.pdf"},
    {"type": "submit_result", "result": "pass"}
]
```

**Example Failure Path:**

```python
[
    {"type": "create_control", "key": "SOX-002"},
    {"type": "schedule_test", "freq": "monthly"},
    {"type": "attach_evidence", "name": "evidence.doc"},
    {"type": "submit_result", "result": "fail"}
]
```

Both paths complete the workflow correctly, but differ in the final outcome and reward.

### Reward Structure

The environment uses reward shaping to guide learning:

- **Step rewards**: `0.25` for each valid state transition (steps 1-4)
- **Success bonus**: `+0.5` bonus on final step if `result == "pass"`
- **Invalid actions**: `0.0` reward with error message

**Reward Calculation:**

- Successful trajectory (pass): `0.25 + 0.25 + 0.25 + 0.75 = 1.5` total reward
- Failure trajectory (fail): `0.25 + 0.25 + 0.25 + 0.25 = 1.0` total reward
- Incomplete trajectory: `0.25 × n` where `n` is number of valid steps completed

The reward structure incentivizes:

1. Following the correct sequence
2. Completing all steps
3. Achieving successful outcomes (pass results)

### Verifier Integration

The environment implements trace logging for external verifier integration through the `get_trace()` method.

#### Step Logging

Each step generates a `StepLog` dataclass containing:

- `step`: Step number (1-indexed)
- `state_before`: State before action execution
- `action`: The action dictionary that was executed
- `state_after`: State after action execution
- `result`: Result code (`"control_created"`, `"test_scheduled"`, `"evidence_attached"`, `"result_submitted"`, `"invalid"`, `"finished"`)
- `message`: Human-readable message describing the step outcome
- `reward`: Reward received for this step
- `done`: Whether episode terminated after this step

#### Trace Format

The `get_trace()` method returns a JSON-serializable list of step logs:

```python
[
    {
        "step": 1,
        "state_before": "dashboard",
        "action": {"type": "create_control", "key": "SOX-001"},
        "state_after": "control_created",
        "result": "control_created",
        "message": "Control 'SOX-001' created.",
        "reward": 0.25,
        "done": false
    },
    # ... additional steps
]
```

This trace format enables:

- **External verification**: Verifiers can analyze complete trajectories
- **Debugging**: Full visibility into agent behavior
- **Evaluation**: Automated assessment of task completion
- **Reproducibility**: Complete record of environment interactions

### Test Execution

The test suite (`src/run_episode.py`) executes two predefined trajectories:

1. **Successful Trajectory**: Completes workflow with `result: "pass"`
2. **Failure Trajectory**: Completes workflow with `result: "fail"`

**Running Tests:**

```bash
PYTHONPATH="/Users/Diane/Desktop/PI Verifier Test" python3 src/run_episode.py
```

### Test Outcomes and Findings

#### Successful Trajectory Results

**Execution Summary:**

- **Total reward**: `1.5` (0.25 + 0.25 + 0.25 + 0.75)
- **Steps completed**: 4/4
- **Final result**: `"pass"`
- **Episode status**: Completed successfully

**State Transitions:**

1. `dashboard` → `control_created` (reward: 0.25)
2. `control_created` → `test_scheduled` (reward: 0.25)
3. `test_scheduled` → `evidence_attached` (reward: 0.25)
4. `evidence_attached` → `result_submitted` (reward: 0.75, includes 0.5 bonus)

**Key Observations:**

- All state transitions executed correctly
- Reward shaping provided incremental feedback
- Success bonus correctly applied for pass result
- Episode terminated appropriately after result submission

#### Failure Trajectory Results

**Execution Summary:**

- **Total reward**: `1.0` (0.25 + 0.25 + 0.25 + 0.25)
- **Steps completed**: 4/4
- **Final result**: `"fail"`
- **Episode status**: Completed (without success bonus)

**State Transitions:**

1. `dashboard` → `control_created` (reward: 0.25)
2. `control_created` → `test_scheduled` (reward: 0.25)
3. `test_scheduled` → `evidence_attached` (reward: 0.25)
4. `evidence_attached` → `result_submitted` (reward: 0.25, no bonus)

**Key Observations:**

- Workflow completed correctly despite failure outcome
- No success bonus applied (correct behavior)
- Reward difference (1.0 vs 1.5) correctly penalizes failure
- State machine enforced correct sequence regardless of outcome

#### Overall Findings

**Environment Functionality:**

- State machine correctly enforces sequential workflow
- Reward shaping provides appropriate learning signal
- Success bonus correctly differentiates pass/fail outcomes
- Episode termination works as expected
- Trace logging captures complete trajectory information

**Verifier Readiness:**

- Trace format is JSON-serializable and complete
- Step logs contain all necessary information for verification
- State transitions are clearly documented
- Reward signals are properly structured

**Design Validation:**

- Deterministic behavior enables reproducible testing
- Minimal observation space sufficient for task completion
- Action validation prevents invalid state transitions
- Reward structure incentivizes correct behavior

**Potential Improvements:**

- Add support for multiple episodes per reset
- Implement action masking for invalid actions
- Add more granular reward signals for partial completion
- Support for parallel control workflows

## Quick Start

### Running the GRC Test Environment

To test the GRC environment with predefined trajectories:

1. **Install dependencies:**

   ```bash
   pip3 install -r src/requirements.txt
   ```

2. **Run the test script:**
   ```bash
   PYTHONPATH="$(pwd)" python3 src/run_episode.py
   ```

This executes two test trajectories (successful and failure paths) and outputs complete trace logs in JSON format.

## Usage

### Creating a Custom Environment

1. Use `src/environments/grc_test_env.py` as a reference or create a new environment:

   ```bash
   cp src/environments/grc_test_env.py src/environments/my_task.py
   ```

2. Implement your environment class:

   - Extend `gymnasium.Env` or use Verifiers base classes (`SingleTurnEnv`, `MultiTurnEnv`, or `ToolEnv`)
   - Define state machine and transitions
   - Implement reward functions
   - Add trace logging via `get_trace()` method for verifier integration

3. Update `configs/example_exp/orch.toml`:

   ```toml
   [environment]
   id = "src.environments.my_task:load_environment"
   ```

   Or use the environment directly if it doesn't require a loader function.

### Running Evaluations

Quick evaluation with an OpenAI model:

```bash
export PATH="$HOME/.local/bin:$PATH"
uv run vf-eval <environment-name> -m <model-name>
```

### Running RL Training

Launch training with the configured experiment:

```bash
export PATH="$HOME/.local/bin:$PATH"
uv run rl \
  --trainer @ configs/example_exp/train.toml \
  --orchestrator @ configs/example_exp/orch.toml \
  --inference @ configs/example_exp/infer.toml
```

Adjust GPU allocation based on hardware:

```bash
uv run rl \
  --trainer @ configs/example_exp/train.toml \
  --orchestrator @ configs/example_exp/orch.toml \
  --inference @ configs/example_exp/infer.toml \
  --trainer-gpus 2 --inference-gpus 6
```

## Environment Upload (Optional)

To share your environment on Prime Intellect's Environments Hub:

1. Initialize with Prime CLI:

   ```bash
   prime env init <your-env-name>
   ```

2. Implement and test your environment locally

3. Upload:

   ```bash
   prime env upload
   ```

4. Others can then install:
   ```bash
   prime env install <owner>/<environment-name>
   ```

## Next Steps

1. Replace `example_env.py` with your actual task implementation
2. Define reward functions (rubrics) for your task
3. Adjust configuration files for your specific requirements
4. Test locally before running full training
5. Monitor training progress and tune hyperparameters

## Resources

- [Verifiers Documentation](https://verifiers.readthedocs.io/)
- [Prime Intellect Docs](https://docs.primeintellect.ai/)
- [Environments Hub](https://github.com/PrimeIntellect-ai/verifiers)

## Notes

- The `vf-setup` command referenced in some documentation may not be available; config files are provided manually
- Environment IDs in `orch.toml` use Python module path format: `module.path:function_name`
- All config files are in TOML format for readability and easy editing
