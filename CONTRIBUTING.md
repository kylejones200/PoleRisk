# Contributing to Soil Moisture Analysis

Thank you for your interest in contributing to this project! This document outlines the process for contributing to the Soil Moisture Analysis project.

## How to Contribute

1. **Fork the repository** on GitHub
2. **Clone your fork** locally
3. **Create a new branch** for your changes
4. **Make your changes** and commit them
5. **Push your changes** to your fork
6. **Open a pull request**

## Code Style

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) style guide
- Use 4 spaces for indentation
- Keep lines under 88 characters (PEP 8)
- Write docstrings for all public functions and classes
- Add type hints for function parameters and return values

## Commit Messages

- Use the present tense ("Add feature" not "Added feature")
- Use the imperative mood ("Move cursor to..." not "Moves cursor to...")
- Keep the first line under 50 characters
- Reference issues and pull requests liberally

## Reporting Issues

When reporting issues, please include:
- A clear description of the problem
- Steps to reproduce the issue
- Expected vs. actual behavior
- Any relevant error messages
- Your environment (OS, Python version, etc.)

## Development Setup

1. Install uv (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/kylejones200/polerisk.git
   cd polerisk
   uv sync --group dev
   ```

   This will:
   - Create a virtual environment automatically
   - Install all runtime dependencies
   - Install all development dependencies (pytest, black, ruff, etc.)

3. Run tests:
   ```bash
   uv run pytest
   ```

4. Run linting:
   ```bash
   uv run ruff check .
   ```

5. Format code:
   ```bash
   uv run black .
   uv run isort .
   ```

## License

By contributing, you agree that your contributions will be licensed under the project's [MIT License](LICENSE).
