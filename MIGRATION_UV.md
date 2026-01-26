# Migration to uv

This document outlines the migration from pip/requirements.txt to uv for dependency management.

## Overview

The project has been migrated from using `pip` and `requirements*.txt` files to using `uv` with `pyproject.toml` as the single source of truth. The `uv.lock` file ensures reproducible builds.

## Installation

### Old (pip)
```bash
pip install polerisk
```

### New (uv)
```bash
# Install uv first (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install the package
uv pip install polerisk

# Or for development, clone and sync
git clone https://github.com/kylejones200/polerisk.git
cd polerisk
uv sync --group dev
```

## Development Setup

### Old (pip + venv)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### New (uv)
```bash
uv sync --group dev
```

uv automatically creates and manages the virtual environment.

## Running Commands

### Old (pip)
```bash
# Run tests
pytest

# Run linting
flake8 polerisk
black --check polerisk

# Run type checking
mypy polerisk

# Build package
python -m build
```

### New (uv)
```bash
# Run tests
uv run pytest

# Run linting
uv run ruff check polerisk
uv run black --check polerisk

# Run type checking
uv run mypy polerisk

# Build package
uv run python -m build
```

## Installing Optional Dependencies

### Old (pip)
```bash
pip install polerisk[performance]
pip install polerisk[ml]
pip install polerisk[web]
pip install polerisk[cloud]
pip install polerisk[all]
```

### New (uv)
```bash
# Using uv pip
uv pip install polerisk[performance]
uv pip install polerisk[ml]
uv pip install polerisk[web]
uv pip install polerisk[cloud]
uv pip install polerisk[all]

# Or with uv sync (when working with the repo)
uv sync --extra performance
uv sync --extra ml
uv sync --extra web
uv sync --extra cloud
uv sync --extra all
```

## CI/CD Changes

### Old (GitHub Actions)
```yaml
- name: Install dependencies
  run: |
    pip install -r requirements.txt
    pip install -r requirements-dev.txt

- name: Run tests
  run: pytest
```

### New (GitHub Actions)
```yaml
- name: Install uv
  uses: astral-sh/setup-uv@v5
  with:
    version: "latest"

- name: Install dependencies
  run: |
    uv sync --frozen --group dev

- name: Run tests
  run: |
    uv run pytest
```

## Key Benefits

1. **Faster**: uv is 10-100x faster than pip
2. **Reproducible**: `uv.lock` ensures exact dependency versions
3. **Single source of truth**: `pyproject.toml` contains all dependency information
4. **Better error messages**: Clearer dependency resolution errors
5. **Automatic virtual environment management**: No need to manually create/activate venvs

## File Changes

- ✅ `pyproject.toml` - Updated with all dependencies using PEP 621 format
- ✅ `uv.lock` - Generated lock file for reproducible builds
- ⚠️ `requirements*.txt` - Marked as legacy (kept for backward compatibility)
- ✅ `.github/workflows/*.yml` - Updated to use uv
- ✅ `Dockerfile` - Updated to use uv
- ✅ `README.md` - Updated installation instructions
- ✅ `CONTRIBUTING.md` - Updated development setup instructions

## Legacy Files

The following files are kept for backward compatibility but are no longer the source of truth:
- `requirements.txt`
- `requirements-dev.txt`
- `requirements-performance.txt`
- `requirements-docs.txt`
- `setup.py` (kept for build compatibility)
- `setup.cfg` (kept for tool configuration)

All dependency information is now in `pyproject.toml` and `uv.lock`.

## Troubleshooting

### uv command not found
```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or on Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Lock file out of sync
```bash
# Regenerate lock file
uv lock
```

### Virtual environment issues
```bash
# Remove old venv and recreate
rm -rf .venv
uv sync
```

## Additional Resources

- [uv documentation](https://docs.astral.sh/uv/)
- [PEP 621 - Project metadata](https://peps.python.org/pep-0621/)
- [uv GitHub repository](https://github.com/astral-sh/uv)

