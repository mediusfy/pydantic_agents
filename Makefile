.DEFAULT_GOAL := help

IMAGE ?= pydantic-agents:dev
PORT  ?= 8080

.PHONY: help install lint lint-fix format typecheck test test-unit test-integration cov smoke smoke-deploy recent-context serve seed seed-apply docker-build lock lock-check ci clean eval

help: ## Show this help
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Sync the venv with dev + vector + turso extras (uv)
	uv sync --extra dev --extra vector --extra turso

lint: ## ruff check (same scope as CI)
	uv run ruff check src tests scripts

lint-fix: ## ruff check --fix
	uv run ruff check --fix src tests scripts

format: ## ruff format
	uv run ruff format src tests scripts

typecheck: ## mypy over src
	uv run mypy src

# -n auto runs the tests in parallel, one pytest-xdist worker per CPU (as CI does). Each test must pass on its own:
# a worker may run any test first. Debug one test serially with `uv run pytest <path>::<test> -q`.
PYTEST_PARALLEL ?= -n auto

test: ## Full test suite (parallel)
	uv run pytest tests -q $(PYTEST_PARALLEL)

test-unit: ## Unit tests only
	uv run pytest tests/unit -q $(PYTEST_PARALLEL)

test-integration: ## Integration tests only
	uv run pytest tests/integration -q $(PYTEST_PARALLEL)

cov: ## Tests with coverage report
	uv run pytest tests -q $(PYTEST_PARALLEL) --cov=pydantic_agents --cov-report=term-missing

smoke: ## Import the MCP server and count its tools (mirrors CI smoke job)
	uv run python -c "import asyncio; from pydantic_agents.mcp_server import mcp; print(len(asyncio.run(mcp.list_tools())), 'tools')"

recent-context: ## Print .ai/recent_context.md from the ai-recent-context branch (notes from merged PRs)
	@git fetch -q origin +refs/heads/ai-recent-context:refs/remotes/origin/ai-recent-context \
		|| { echo "make recent-context: could not fetch the ai-recent-context branch from origin (see git's error above)." >&2; exit 1; }
	@git show refs/remotes/origin/ai-recent-context:.ai/recent_context.md

smoke-deploy: ## After a deploy: call run_review and run_security through the MCP endpoint (costs tokens; needs MCP_URL/MCP_KEY or LITELLM_BASE_URL/LITELLM_VIRTUAL_KEY)
	uv run python scripts/post_deploy_smoke.py

serve: ## Run the MCP server locally on $(PORT)
	uv run uvicorn pydantic_agents.mcp_server:create_http_app --factory --host 127.0.0.1 --port $(PORT)

seed: ## Dry-run the vector knowledge-base refresh
	uv run python scripts/seed_projects.py

seed-apply: ## Apply the refresh (needs DATABASE_URL, e.g. via kubectl port-forward)
	uv run python scripts/seed_projects.py --apply

docker-build: ## Build the image locally ($(IMAGE))
	docker build -t $(IMAGE) .

# The lock targets the production image only: linux/arm64, CPython 3.12. Installing it on another platform
# (e.g. x86 dev machines) fails with "no matching wheel"; use `pip install -e .[dev]` locally instead.
LOCK_ARGS = pyproject.toml requirements-build.in requirements-cpu.in --extra vector --extra turso --generate-hashes \
	--python-platform aarch64-unknown-linux-gnu --python-version 3.12 --only-binary :all: \
	--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --emit-index-url

lock: ## Regenerate requirements.lock (hash-pinned, linux/arm64 py3.12) used by the Dockerfile
	uv pip compile $(LOCK_ARGS) -o requirements.lock

lock-check: ## Fail if requirements.lock or uv.lock no longer satisfies pyproject.toml (new upstream releases are not drift)
	uv lock --check
	cp requirements.lock .requirements.lock.check
	uv pip compile $(LOCK_ARGS) -o .requirements.lock.check -q
	@grep -v '^#' requirements.lock > .requirements.lock.a; grep -v '^#' .requirements.lock.check > .requirements.lock.b; \
		diff -q .requirements.lock.a .requirements.lock.b >/dev/null; rc=$$?; \
		rm -f .requirements.lock.a .requirements.lock.b .requirements.lock.check; \
		if [ $$rc -ne 0 ]; then echo "requirements.lock is stale; run 'make lock'"; exit 1; fi

ci: lint typecheck test smoke lock-check ## Everything CI runs

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage dist build
	find . -name __pycache__ -type d -not -path './.venv/*' -prune -exec rm -rf {} +

# AGENT=review (or AGENT='review|security') runs only those providers' cases, from a config that
# scripts/eval_config.py writes (promptfoo's --filter-providers rejects tests naming a dropped provider).
# --no-cache: a cached agent answer would hide a regression. REPEAT=3 runs every case three times to tell a flaky case from a regression (promptfoo reports the pass rate).
AGENT  ?=
REPEAT ?= 1
eval: ## Run promptfoo agent evals (needs LITELLM_BASE_URL / LITELLM_VIRTUAL_KEY); AGENT=name, REPEAT=n
ifneq ($(AGENT),)
	uv run python scripts/eval_config.py '$(AGENT)'
	promptfoo eval --no-cache -c .promptfoo-filtered.yaml $(if $(filter-out 1,$(REPEAT)),--repeat $(REPEAT))
else
	promptfoo eval --no-cache $(if $(filter-out 1,$(REPEAT)),--repeat $(REPEAT))
endif
