# Project task runner for torchmatch.
#
# Run recipes from inside `nix develop` (or any shell with the project venv on
# PATH). For editable iteration on sources/, run `uv sync --extra <variant>
# --all-groups` once inside the dev shell.

set shell := ["bash", "-euo", "pipefail", "-c"]

# List available recipes.
default:
    @just --list

# Run the test suite (defaults to tests/; pass paths or pytest flags to narrow).
test *args:
    pytest {{ args }}

# Run the Ruff linter (forwards any ruff arguments).
lint *args:
    ruff check . {{ args }}

# Format the repository via treefmt.
fmt *args:
    nix fmt -- {{ args }}

# Validate docyard.toml, content paths, and build prerequisites.
docs-check:
    bunx "docyard@$(jq -r .docyard docyard.lock)" check

# Serve the docs site locally with live reload at http://127.0.0.1:3000.
docs-serve:
    bunx "docyard@$(jq -r .docyard docyard.lock)" dev

# Build the static docs site into dist/.
docs-build:
    NODE_OPTIONS="--max-old-space-size=4096" bunx "docyard@$(jq -r .docyard docyard.lock)" build

# Preview the built docs site from dist/.
docs-preview:
    bunx "docyard@$(jq -r .docyard docyard.lock)" preview
