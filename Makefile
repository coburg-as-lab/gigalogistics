# GigaLogistics: `make <target>`, targets below (each with a ## comment). pytest and the golden check always run
# single-threaded (tests/conftest.py, tests/golden/cases.py); THREADS (default 4) only affects eval-final.
PYTHON ?= python
THREADS ?= 4
export OMP_WAIT_POLICY ?= PASSIVE

.PHONY: build test test-fast coverage golden eval-final lint format typecheck clean

build:            ## compile csrc/libgigalog.so (gcc + OpenMP)
	$(PYTHON) -c "from gigalog.env import build; build()"

test: build       ## pytest suite
	$(PYTHON) -m pytest -q tests

test-fast: build  ## pytest without the tests marked slow (> ~3 s each)
	$(PYTHON) -m pytest -q -m "not slow" tests

coverage: build   ## pytest with a line-coverage report of gigalog/ (needs pytest-cov, in the dev extras)
	$(PYTHON) -m pytest -q --cov=gigalog --cov-report=term-missing:skip-covered tests

golden: build     ## bit-identical regression check against the stored golden stats
	$(PYTHON) tests/golden/check.py

eval-final: build ## full final eval set into results/v6 (about 1 h on 4 threads; see scripts/eval_final.sh -h)
	PYTHON=$(PYTHON) T=$(THREADS) bash scripts/eval_final.sh $(EVAL_ARGS)

# C files: gigalog.c plus any headers, also in csrc/ subfolders. clang-format runs only once csrc has a style file.
C_SOURCES = $(shell find csrc -name '*.c' -o -name '*.h' | sort)
HAVE_CLANG_STYLE = $(wildcard .clang-format)

lint:             ## ruff lint + format check, clang-format check of the C core (if .clang-format exists)
	ruff check .
	ruff format --check .
ifneq ($(HAVE_CLANG_STYLE),)
	clang-format --dry-run --Werror $(C_SOURCES)
endif

format:           ## apply ruff format + safe ruff fixes, and clang-format (if .clang-format exists)
	ruff check --fix .
	ruff format .
ifneq ($(HAVE_CLANG_STYLE),)
	clang-format -i $(C_SOURCES)
endif

typecheck:        ## mypy on gigalog/ (config in pyproject.toml)
	$(PYTHON) -m mypy

clean:            ## remove build products and caches (not runs/, media/ or results)
	rm -f csrc/libgigalog.so csrc/libgigalog.so.tmp* csrc/libgigalog.so.cflags
	find . -name __pycache__ -type d -not -path "./viewer/node_modules/*" -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov *.egg-info build viewer/dist
