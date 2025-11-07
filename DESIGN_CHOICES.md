# Design Choices

This document outlines the key design decisions made in setting up this Prime Intellect Verifiers project.

## Project Structure

### `src/` Layout

- **Choice**: Standard Python package structure with `src/` directory
- **Rationale**:
  - Better separation of source code from configuration and documentation
  - Easier to build and distribute as a package if needed
  - Common Python project convention

### Module Organization

- **Choice**: Environments in `src/environments/` subdirectory
- **Rationale**:
  - Clear namespace for environment implementations
  - Easy to add multiple environments without cluttering root
  - Supports import paths like `src.environments.my_task:load_environment`

## Configuration Management

### Separate TOML Files

- **Choice**: Three separate config files (`train.toml`, `orch.toml`, `infer.toml`)
- **Rationale**:
  - Clear separation of concerns (training, orchestration, inference)
  - Independent tuning of each component
  - Easier to swap configurations for different experiments
  - Matches Prime Intellect Verifiers documentation patterns

### TOML Format

- **Choice**: TOML over JSON/YAML for configuration
- **Rationale**:
  - Human-readable with comments support
  - Type-safe (better than JSON)
  - Standard format for Python projects (`pyproject.toml` compatibility)
  - Native support in modern Python tooling

## Dependency Management

### `uv` Package Manager

- **Choice**: Use `uv` instead of `pip` or `poetry`
- **Rationale**:
  - Fast dependency resolution (written in Rust)
  - Modern Python package management standard
  - Required/used by Prime Intellect tools
  - Automatic virtual environment management

### Minimal Dependencies

- **Choice**: Only `verifiers` as explicit dependency
- **Rationale**:
  - Avoid dependency bloat
  - Let `verifiers` manage its own dependencies
  - Add specific dependencies as needed for custom environments

## Environment Template

### Function-Based Entry Point

- **Choice**: `load_environment()` function pattern
- **Rationale**:
  - Standard Verifiers interface
  - Flexible - can accept kwargs for configuration
  - Easy to test and mock
  - Supports both local and hub-deployed environments

### Base Class Options

- **Choice**: Template supports `SingleTurnEnv`, `MultiTurnEnv`, `ToolEnv`
- **Rationale**:
  - Covers all major Verifiers environment types
  - Provides clear guidance on which to use
  - Template is flexible enough for any task type

## Configuration Defaults

### Conservative Training Parameters

- **Choice**: Moderate learning rate, batch sizes, and step counts
- **Rationale**:
  - Safe defaults that work for testing
  - Clearly documented for easy adjustment
  - Users can scale up based on hardware

### Environment ID Format

- **Choice**: Python module path format (`module.path:function_name`)
- **Rationale**:
  - Works for local development
  - Can be swapped to Prime Intellect hub IDs later
  - Clear and unambiguous

## Documentation

### Comprehensive README

- **Choice**: Detailed setup and usage instructions
- **Rationale**:
  - Reduces onboarding time
  - Documents all necessary steps
  - Includes troubleshooting hints

### Design Choices Document

- **Choice**: Separate document explaining decisions
- **Rationale**:
  - Makes it easy to understand why things are structured this way
  - Helps with future modifications
  - Useful for team collaboration

## Virtual Environment

### `.venv/` Directory

- **Choice**: Standard `.venv/` name (managed by `uv`)
- **Rationale**:
  - Conventional Python virtual environment location
  - Automatically ignored by `.gitignore`
  - Works with all Python tooling

## Future Considerations

### Scalability

- Structure supports multiple environments and experiments
- Config files can be duplicated for new experiments
- Module structure allows code reuse between environments

### Extensibility

- Easy to add new reward functions/rubrics
- Config structure supports additional parameters
- Template can be extended for specific use cases

### Integration

- Ready for Prime Intellect Environments Hub upload
- Compatible with external model providers
- Supports both local and distributed training
