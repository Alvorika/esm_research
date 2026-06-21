PYTHON ?= uv run python

.PHONY: audit validate-results tables figures smoke-test all

audit:
	$(PYTHON) scripts/rebuild_release_materials.py audit

validate-results:
	$(PYTHON) scripts/rebuild_release_materials.py validate-results

tables:
	$(PYTHON) scripts/rebuild_release_materials.py tables

figures:
	$(PYTHON) scripts/rebuild_release_materials.py figures

smoke-test:
	$(PYTHON) scripts/rebuild_release_materials.py smoke-test

all:
	$(PYTHON) scripts/rebuild_release_materials.py all
