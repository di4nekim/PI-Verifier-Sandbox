# Educational Grading Environment with Prime Intellect Verifiers

A reinforcement learning environment for automated grading of student programming assignments using Prime Intellect Verifiers. Supports both Prime Intellect Cloud sandboxes and local Docker execution.

## Overview

This project implements a long-horizon grading task where an RL agent learns to:

- Read and grade student code submissions
- Apply grading rubrics consistently
- Calculate late penalties from deadlines
- Generate feedback and summary reports

**Key Features:**

- 🔄 Sandbox abstraction supporting Prime Cloud and local Docker
- 📊 Multi-step grading workflow with 6 tools
- ✅ Comprehensive verifiers for accuracy and policy compliance
- 🎯 Reward shaping for correct grading behavior
- 📈 Full trace logging for reproducibility

## Project Structure

```
.
├── src/
│   ├── environments/
│   │   └── grading_env.py           # Main grading environment
│   ├── sandbox/
│   │   ├── provider.py              # Abstract sandbox interface
│   │   ├── prime_provider.py        # Prime Intellect Cloud backend
│   │   ├── docker_provider.py       # Local Docker backend
│   │   └── factory.py               # Provider selection logic
│   └── evaluation/
│       ├── completeness_verifier.py # Check all submissions graded
│       ├── accuracy_verifier.py     # Compare vs ground truth
│       ├── policy_verifier.py       # Validate late penalties
│       └── trajectory_verifier.py   # Check tool usage patterns
├── data/
│   ├── submissions/                 # Student Python submissions
│   ├── graded/                      # Generated feedback files
│   ├── assignment_rubric.txt        # Grading criteria
│   ├── deadlines.json               # Submission deadlines
│   └── ground_truth_grades.json     # Expected grades for verifiers
├── configs/
│   └── grading_exp/
│       ├── train.toml               # Training configuration
│       └── orch.toml                # Orchestrator configuration
├── grading_env.py                   # Top-level environment wrapper
├── pyproject.toml                   # Project dependencies
└── README.md                        # This file
```

## Quick Start

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd PI-Grading
```

### 2. Install Dependencies

**Install uv package manager (if not already installed):**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Install Prime CLI:**

```bash
uv tool install prime
```

**Install project dependencies:**

```bash
uv sync
```

**Activate virtual environment:**

```bash
source .venv/bin/activate
```

### 3. Prerequisites

#### For Local Docker Sandbox:

- Install [Docker Desktop](https://www.docker.com/products/docker-desktop)
- Start Docker Desktop
- Verify Docker is running:
  ```bash
  docker ps
  ```

#### For Prime Intellect Cloud Sandbox:

- Create a Prime Intellect account at [primeintellect.ai](https://primeintellect.ai)
- Authenticate:
  ```bash
  prime login
  ```
- Purchase tokens for inference and sandbox usage

### 4. Configure Sandbox Provider

**Option A: Use Environment Variable (Recommended)**

```bash
# Use local Docker (default, free)
export SANDBOX_PROVIDER=local

# OR use Prime Intellect Cloud (scalable, paid)
export SANDBOX_PROVIDER=prime
```

**Option B: Create .env File**

```bash
cp .env.local.example .env
# Edit .env and set SANDBOX_PROVIDER=local or SANDBOX_PROVIDER=prime
```

## Running Evaluations

### Quick Evaluation (1 task, 2 rollouts)

```bash
# With local Docker sandbox
SANDBOX_PROVIDER=local prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 2

# With Prime Cloud sandbox
SANDBOX_PROVIDER=prime prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 2
```

**Expected output:**

- Agent grades 4 student submissions
- Generates individual feedback files in `data/graded/`
- Creates summary report with statistics
- Total time: ~15-20 seconds

### View Available Models

```bash
prime inference models
```

**Cost-effective options:**

- `openai/gpt-4o-mini` ($0.15/$0.6 per 1M tokens)
- `google/gemini-2.5-flash-002` ($0.1/$0.4 per 1M tokens)
- `deepseek/deepseek-chat` ($0.5/$1.5 per 1M tokens)

**More powerful options:**

- `anthropic/claude-3.5-sonnet-20241022` ($3/$15 per 1M tokens)
- `openai/gpt-5-chat` ($1.25/$10 per 1M tokens)

### Extended Evaluation

```bash
# More rollouts for better statistics
prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 10

# Using different model
prime env eval grading_env -m anthropic/claude-3.5-sonnet-20241022 -n 1 -r 5

# Custom output directory
prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 2 -o my_results
```

### Inspecting Results

```bash
# List evaluation runs
ls -lh outputs/evals/grading_env--openai--gpt-4o-mini/

# View generated feedback
cat data/graded/student_001_feedback.txt

# View summary report
cat data/graded/summary_report.txt

# Check evaluation metadata
cat outputs/evals/grading_env--openai--gpt-4o-mini/<run_id>/metadata.json
```

## Training the Model

### Understanding the Training Process

The training process uses reinforcement learning (PPO) to optimize an agent to grade submissions accurately:

1. **Agent generates grading actions** (read files, check deadlines, write feedback)
2. **Environment returns rewards** (+0.5 per graded submission, +2.0 for completing all)
3. **Verifiers evaluate accuracy** (compare grades to ground truth)
4. **Policy is updated** to maximize reward and accuracy

### Configuration Files

**Training Config** (`configs/grading_exp/train.toml`):

- Model settings (base model, learning rate)
- Training hyperparameters (batch size, steps)
- PPO parameters (clip range, entropy coefficient)

**Orchestrator Config** (`configs/grading_exp/orch.toml`):

- Environment settings (data paths, sandbox provider)
- Rollout management (concurrent rollouts, max length)
- Evaluation verifiers and pass criteria

### Running Training

**Basic training run:**

```bash
vf-train configs/grading_exp/train.toml
```

**With custom sandbox provider:**

```bash
# Train with local Docker
SANDBOX_PROVIDER=local vf-train configs/grading_exp/train.toml

# Train with Prime Cloud (for large-scale runs)
SANDBOX_PROVIDER=prime vf-train configs/grading_exp/train.toml
```

**Monitor training progress:**

Training logs are saved to `outputs/train/` with:

- Checkpoint files (model weights)
- Training metrics (loss, reward)
- Evaluation results from verifiers

**Expected training time:**

- **2000 steps** (default): ~2-4 hours on CPU
- **GPU acceleration**: Use `--trainer-gpus` and `--inference-gpus` flags
- **Cloud training**: Use Prime Cloud for distributed training

### Advanced Training Options

```bash
# Custom number of training steps
vf-train configs/grading_exp/train.toml --max-steps 5000

# Resume from checkpoint
vf-train configs/grading_exp/train.toml --resume outputs/train/<checkpoint>/

# Enable Weights & Biases logging
# First edit configs/grading_exp/train.toml:
#   [logging]
#   use_wandb = true
#   wandb_project = "grading-environment"
vf-train configs/grading_exp/train.toml
```

## Switching Between Sandboxes

### Sandbox Comparison

| Feature         | Local Docker               | Prime Intellect Cloud             |
| --------------- | -------------------------- | --------------------------------- |
| **Cost**        | Free                       | Pay per sandbox hour              |
| **Speed**       | Fastest (local)            | Network latency                   |
| **Setup**       | Docker Desktop required    | Prime account + tokens            |
| **Scalability** | Limited by local resources | Unlimited cloud resources         |
| **Use Case**    | Development & testing      | Production & large-scale training |

### Method 1: Environment Variable (Per-Command)

```bash
# Run evaluation with Docker
SANDBOX_PROVIDER=local prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 2

# Run evaluation with Prime Cloud
SANDBOX_PROVIDER=prime prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 2

# Run training with Docker
SANDBOX_PROVIDER=local vf-train configs/grading_exp/train.toml

# Run training with Prime Cloud
SANDBOX_PROVIDER=prime vf-train configs/grading_exp/train.toml
```

### Method 2: Export for Session

```bash
# Set for all commands in current shell session
export SANDBOX_PROVIDER=local

# Now all commands use Docker
prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 2
vf-train configs/grading_exp/train.toml

# Switch to Prime Cloud
export SANDBOX_PROVIDER=prime

# Now all commands use Prime Cloud
prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 2
vf-train configs/grading_exp/train.toml
```

### Method 3: .env File (Persistent)

```bash
# Create .env file
cp .env.local.example .env

# Edit .env file
# Set: SANDBOX_PROVIDER=local
# or:  SANDBOX_PROVIDER=prime

# No need to set environment variable - automatically loaded
prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 2
```

### Verifying Sandbox Configuration

```bash
# Check current setting
echo "Current SANDBOX_PROVIDER: ${SANDBOX_PROVIDER:-local (default)}"

# Test Docker sandbox
SANDBOX_PROVIDER=local python3 -c "
from src.sandbox import create_sandbox_provider
import asyncio

async def test():
    provider = create_sandbox_provider()
    print(f'Provider: {type(provider).__name__}')
    sandbox_id = await provider.create()
    print(f'Sandbox ID: {sandbox_id}')
    await provider.cleanup(sandbox_id)
    print('✅ Docker sandbox working!')

asyncio.run(test())
"

# Test Prime Cloud sandbox
SANDBOX_PROVIDER=prime python3 -c "
from src.sandbox import create_sandbox_provider
import asyncio

async def test():
    provider = create_sandbox_provider()
    print(f'Provider: {type(provider).__name__}')
    sandbox_id = await provider.create()
    print(f'Sandbox ID: {sandbox_id}')
    await provider.cleanup(sandbox_id)
    print('✅ Prime Cloud sandbox working!')

asyncio.run(test())
"
```

## Environment Details

### Grading Workflow

The agent follows this workflow:

1. **List submissions** → See all 4 student files
2. **Read rubric** → Understand grading criteria
3. **For each student:**
   - Read submission code
   - Check deadline status
   - Grade according to rubric
   - Calculate late penalty
   - Write feedback file
4. **Generate summary** → Statistics and grade distribution

### Available Tools

The agent has access to 6 tools:

1. `list_submissions()` → Lists all ungraded submissions
2. `read_submission(filename)` → Reads a student's code
3. `read_rubric()` → Gets grading criteria
4. `check_deadline(student_id)` → Gets deadline info and late penalty
5. `write_feedback(...)` → Writes graded feedback file
6. `generate_summary()` → Creates summary report

### Reward Structure

- **+0.5** for each successfully graded submission
- **+2.0** for generating summary after grading all submissions
- **+0.1** for valid exploratory actions (reading files)
- **0.0** for errors or invalid actions

**Maximum possible reward:** 4.0 (4 students × 0.5 + 2.0 summary bonus)

### Evaluation Verifiers

Four verifiers assess agent performance:

1. **CompletenessVerifier** → Checks all 4 submissions were graded
2. **AccuracyVerifier** → Compares grades to ground truth
3. **PolicyVerifier** → Validates late penalty application
4. **TrajectoryVerifier** → Ensures correct tool usage sequence

**Pass Criteria** (from `configs/grading_exp/orch.toml`):

- Minimum 75% grading accuracy
- 100% completeness (all submissions graded)

## Troubleshooting

### Docker Issues

```bash
# Check Docker is running
docker ps

# If not running, start Docker Desktop

# Pull Python image if needed
docker pull python:3.11-slim

# Check Docker permissions
docker run hello-world
```

### Prime Cloud Issues

```bash
# Check authentication
prime auth status

# Re-authenticate if needed
prime auth login

# Check sandbox access
prime sandboxes list

# Verify tokens balance
prime account balance
```

### Import Errors

```bash
# Ensure virtual environment is activated
source .venv/bin/activate

# Reinstall dependencies
uv sync

# Verify installation
python3 -c "import verifiers; print(verifiers.__version__)"
```

### Evaluation Warnings

**"eval_dataset is not set, falling back to train dataset"**

- ✅ Normal - we only have one grading task
- Not a problem for this use case

**"Neither 'answer' nor 'info' column found"**

- ❌ Should be fixed - means ground truth isn't loaded
- Check `data/ground_truth_grades.json` exists
- Verify `src/environments/grading_env.py` loads it

## Development

### Running Tests

```bash
# Test grading environment
python3 tests/test_grading_env.py

# Test evaluation verifiers
python3 tests/test_verifiers.py

# Test sandbox providers
./test_both_sandboxes.sh
```

### Modifying the Environment

**To add new tools:**

1. Add tool function to `_create_tools()` in `src/environments/grading_env.py`
2. Update reward calculation in `_calculate_reward()`
3. Test with `prime env eval`

**To change grading data:**

1. Modify files in `data/submissions/`
2. Update `data/ground_truth_grades.json`
3. Adjust `data/deadlines.json`
4. Re-run evaluations

**To modify verifiers:**

1. Edit verifier classes in `src/evaluation/`
2. Update pass criteria in `configs/grading_exp/orch.toml`
3. Test with evaluations

## Common Commands Reference

```bash
# Setup
uv sync                                    # Install dependencies
source .venv/bin/activate                  # Activate environment
prime auth login                           # Authenticate with Prime

# Evaluation
prime env eval grading_env -m openai/gpt-4o-mini -n 1 -r 2  # Quick test
prime inference models                     # List available models
ls data/graded/                           # View graded output

# Training
vf-train configs/grading_exp/train.toml   # Start training
ls outputs/train/                         # View training outputs

# Sandbox Management
export SANDBOX_PROVIDER=local             # Use Docker
export SANDBOX_PROVIDER=prime             # Use Prime Cloud
docker ps                                 # Check Docker
prime sandboxes list                      # Check Prime sandboxes

# Debugging
python3 tests/test_grading_env.py         # Test environment
cat data/graded/student_001_feedback.txt  # View feedback
cat data/graded/summary_report.txt        # View summary
```

## Resources

- [Prime Intellect Verifiers Documentation](https://docs.primeintellect.ai/verifiers/)
- [Prime Intellect Platform](https://primeintellect.ai)
- [Docker Documentation](https://docs.docker.com/)
- [PPO Algorithm Paper](https://arxiv.org/abs/1707.06347)

## License

[Your License Here]

## Contributing

[Your Contributing Guidelines Here]
