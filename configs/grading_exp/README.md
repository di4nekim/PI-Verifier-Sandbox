# Grading Environment Configuration

Configuration files for training and evaluating an RL agent on the grading environment.

## Files

- **`train.toml`** - Training hyperparameters (learning rate, batch size, PPO settings)
- **`orch.toml`** - Orchestrator settings (environment loading, rollouts, evaluation)
- **`infer.toml`** - Inference configuration (model, generation params, prompts)

## Quick Start

### Evaluation (No Training)

Run a quick evaluation with GPT-4:

```bash
vf-eval src.environments.grading_env:load_environment -m gpt-4
```

### RL Training

Train an agent using these configs:

```bash
rl --trainer @ configs/grading_exp/train.toml \
   --orchestrator @ configs/grading_exp/orch.toml \
   --inference @ configs/grading_exp/infer.toml
```

### With GPU Allocation

Specify GPU distribution for training and inference:

```bash
rl --trainer @ configs/grading_exp/train.toml \
   --orchestrator @ configs/grading_exp/orch.toml \
   --inference @ configs/grading_exp/infer.toml \
   --trainer-gpus 2 \
   --inference-gpus 4
```

### Using Local Docker (Default)

By default, sandboxes use local Docker:

```bash
# Docker backend used automatically
rl --trainer @ configs/grading_exp/train.toml \
   --orchestrator @ configs/grading_exp/orch.toml \
   --inference @ configs/grading_exp/infer.toml
```

### Using Prime Intellect Cloud

Switch to Prime Intellect cloud sandboxes:

```bash
SANDBOX_PROVIDER=prime rl \
  --trainer @ configs/grading_exp/train.toml \
  --orchestrator @ configs/grading_exp/orch.toml \
  --inference @ configs/grading_exp/infer.toml
```

## Configuration Details

### train.toml

Key parameters:
- `learning_rate`: 5e-6 (conservative for stability)
- `batch_size`: 16
- `max_steps`: 2000
- PPO settings optimized for long-horizon tasks

### orch.toml

Key settings:
- `rollouts_per_example`: 4 grading attempts per task
- `max_rollout_length`: 50 steps max
- `timeout`: 600s (allows for sandbox operations)
- 4 verifiers for comprehensive evaluation

### infer.toml

Key settings:
- `temperature`: 0.7 (balanced exploration)
- `max_tokens`: 1024 (longer for detailed feedback)
- System prompt with grading rubric and policy
- Tool calling enabled for environment interaction

## Verifiers

The environment uses 4 verifiers for evaluation:

1. **CompletenessVerifier** - All submissions graded (100% required)
2. **AccuracyVerifier** - Grading accuracy vs. ground truth (75% threshold)
3. **PolicyVerifier** - Late penalty compliance (90% threshold)
4. **TrajectoryVerifier** - Efficient tool usage (70% threshold)

## Customization

### Adjust Training Duration

Edit `train.toml`:
```toml
max_steps = 5000  # Longer training
warmup_steps = 500
```

### Change Evaluation Frequency

Edit `orch.toml`:
```toml
[evaluation]
eval_every_n_rollouts = 50  # More frequent evaluation
```

### Modify Agent Behavior

Edit `infer.toml`:
```toml
temperature = 0.3  # More deterministic
max_tokens = 2048  # Longer responses
```

### Update System Prompt

Edit the `system_prompt` in `infer.toml` to change agent behavior.

## Monitoring

Enable Wandb logging in `train.toml`:
```toml
[logging]
use_wandb = true
wandb_project = "grading-environment"
wandb_run_name = "my-experiment"
```

## Troubleshooting

**Issue**: "Connection refused" to Docker
**Fix**: Ensure Docker Desktop is running

**Issue**: Prime Intellect authentication error
**Fix**: Run `prime login` to authenticate

**Issue**: Out of memory
**Fix**: Reduce `batch_size` in `train.toml` or enable `gradient_checkpointing`

**Issue**: Training too slow
**Fix**: Reduce `rollouts_per_example` in `orch.toml` or increase GPU allocation
