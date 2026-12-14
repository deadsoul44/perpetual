SHELL := /bin/bash
PYTHON := $(shell command -v python3 2>/dev/null || command -v python)
VENV_DIR := .venv
# Determine the correct activation script path based on the OS
ifeq ($(OS), Windows_NT)
    VENV_ACTIVATE := $(VENV_DIR)/Scripts/activate
    PY_TEST_CMD := powershell.exe -ExecutionPolicy Bypass -File scripts/run-python-test-all.ps1
else
    VENV_ACTIVATE := $(VENV_DIR)/bin/activate
    PY_TEST_CMD := bash scripts/run-python-test-all.sh
endif

.DEFAULT_GOAL := help
.PHONY: help venv init clean purge build lint py-test py-test-sh py-test-ps py-test-ps-single rust-test test fmt vendor-r gen-r-docs

# This target ensures the virtual environment exists before any python commands run.
venv:
	@if [ ! -d "$(VENV_DIR)" ]; then \
		echo "Creating virtual environment with uv..."; \
		$(PYTHON) -m uv venv $(VENV_DIR); \
	fi


help: ## List all options
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'


init: venv ## Initialise local resources for testing the software
	@echo "Installing Python dependencies..."
	@cp "README.md" "package-python/README_PYTHON.md"
	@cp "LICENSE" "package-python/LICENSE"
	@source $(VENV_ACTIVATE) && \
	    cd package-python && \
	    uv pip install -e ".[dev]" && \
	    cd .. && \
	    uv pip install pandas seaborn && \
	    python scripts/make_resources.py

	@echo "Installing pre-commit hooks..."
	@source $(VENV_ACTIVATE) && \
	    uv pip install pre-commit && \
	    pre-commit install


clean: ## Clean the project using cargo
	cargo clean


purge: ## Delete everything that is NOT tracked by git
	git clean -d -x -f


build: ## Build the project using cargo
	cargo build


lint: ## Lint the project using cargo
	@rustup component add clippy 2> /dev/null
	cargo clippy


py-test: venv ## Test the Python implementation (uses the script matching your OS)
	@echo "Running Python tests..."
	@source $(VENV_ACTIVATE) && \
	    $(PY_TEST_CMD)


py-test-sh: venv ## Test the Python implementation with the bash script
	@echo "Running Python tests..."
	@source $(VENV_ACTIVATE) && \
	    bash scripts/run-python-test-all.sh


py-test-ps: venv ## Test the Python implementation with the PowerShell script
	@echo "Running Python tests..."
	@source $(VENV_ACTIVATE) && \
	    powershell.exe -ExecutionPolicy Bypass -File scripts/run-python-test-all.ps1


py-test-ps-single: venv ## Run the single Python test defined in scripts/run-python-test-single.ps1
	@echo "Running a single Python test..."
	@source $(VENV_ACTIVATE) && \
	    powershell.exe -ExecutionPolicy Bypass -File scripts/run-python-test-single.ps1


rust-test: ## Test the projects Rust implementation
	cargo test


test: venv ## Test the project and all its implementations
	@echo "Running both Rust and Python tests..."
	cargo test
	@source $(VENV_ACTIVATE) && \
	    $(PY_TEST_CMD)


fmt: ## Format the project using cargo
	@rustup component add rustfmt 2> /dev/null
	cargo fmt

vendor-r: ## Vendor core Rust logic into the R package
	@echo "Vendoring core Rust logic..."
	$(PYTHON) scripts/vendor_r.py


gen-r-docs: ## Generate R documentation using roxygen2
	@echo "Generating R documentation..."
	Rscript scripts/generate_r_docs.R
