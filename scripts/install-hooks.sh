#!/bin/bash
# Install git hooks for the project

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HOOKS_DIR="$PROJECT_ROOT/.git/hooks"

echo "Installing git hooks..."

# Copy pre-push hook
if [ -f "$PROJECT_ROOT/.git/hooks/pre-push" ]; then
    cp "$PROJECT_ROOT/.git/hooks/pre-push" "$HOOKS_DIR/pre-push.backup"
    echo "Backed up existing pre-push hook to pre-push.backup"
fi

# Create a new pre-push hook from template
cat > "$HOOKS_DIR/pre-push" << 'HOOK_EOF'
#!/bin/bash

# Pre-push hook to run CI checks before pushing to remote
# This ensures code quality and prevents broken code from being pushed

set -e

echo "========================================="
echo "Running pre-push CI checks..."
echo "========================================="

# Get the project root directory
PROJECT_ROOT="$(git rev-parse --show-toplevel)"
cd "$PROJECT_ROOT"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

# Track if any checks failed
FAILED=0

# Check if uv is available
if ! command -v uv &> /dev/null; then
    # Try common uv locations
    if [ -f "$HOME/.local/bin/uv" ]; then
        UV_CMD="$HOME/.local/bin/uv"
    elif [ -f "$HOME/.cargo/bin/uv" ]; then
        UV_CMD="$HOME/.cargo/bin/uv"
    else
        print_error "uv is not installed or not in PATH!"
        print_error "Install with: curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi
else
    UV_CMD="uv"
fi

# Ensure dependencies are synced
print_info "Syncing dependencies with uv..."
if ! "$UV_CMD" sync --frozen --group dev &>/dev/null; then
    print_warning "Failed to sync dependencies. Attempting to sync..."
    "$UV_CMD" sync --group dev || {
        print_error "Failed to sync dependencies with uv!"
        print_error "Run: uv sync --group dev"
        exit 1
    }
fi

# 1. Check code formatting with black
print_info "Checking code formatting with black..."
if "$UV_CMD" run black --check polerisk tests 2>/dev/null; then
    print_info "Code formatting is correct!"
else
    print_error "Code formatting issues found!"
    print_error "Run: uv run black polerisk tests"
    FAILED=1
fi

# 2. Check linting with ruff
print_info "Checking code style with ruff..."
if "$UV_CMD" run ruff check polerisk --select=E9,F63,F7,F82 2>/dev/null; then
    if "$UV_CMD" run ruff check polerisk --exit-zero 2>/dev/null; then
        print_info "Linting passed!"
    else
        print_warning "Linting issues found (non-blocking)"
    fi
else
    print_error "Critical linting errors found!"
    FAILED=1
fi

# 3. Optional: Type checking with mypy (warn only, don't fail)
print_info "Running type checking with mypy..."
if "$UV_CMD" run mypy polerisk --ignore-missing-imports 2>/dev/null; then
    print_info "Type checking passed!"
else
    print_warning "Type checking found issues (non-blocking)"
fi

# 4. Run tests
print_info "Running tests with pytest..."
if ! "$UV_CMD" run pytest tests/ -v --tb=short 2>/dev/null; then
    print_error "Tests failed!"
    FAILED=1
else
    print_info "All tests passed!"
fi

echo ""
echo "========================================="

# Summary
if [ $FAILED -eq 1 ]; then
    print_error "Pre-push checks FAILED! Push aborted."
    echo ""
    echo "Please fix the issues above before pushing."
    exit 1
else
    print_info "All pre-push CI checks passed! Proceeding with push..."
    echo "========================================="
    exit 0
fi
HOOK_EOF

chmod +x "$HOOKS_DIR/pre-push"
echo "Pre-push hook installed successfully!"
echo ""
echo "The hook will now run before each push:"
echo "  - Black code formatting check"
echo "  - Ruff linting check"
echo "  - Mypy type checking (warn only)"
echo "  - Pytest tests"
echo ""
echo "All checks use uv for dependency management."
echo ""
echo "To disable the hook temporarily, run:"
echo "  git push --no-verify"

