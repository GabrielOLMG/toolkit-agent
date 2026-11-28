.PHONY: instal delete update

PKG_NAME := toolkit-agent
IMPORT_NAME := toolkit_agent

install:
	python -m pip install --no-build-isolation -e .

delete:
	python -m pip uninstall -y $(PKG_NAME)
	@python -c "import importlib.util, shutil, sys; spec = importlib.util.find_spec('$(IMPORT_NAME)'); paths = (spec.submodule_search_locations if spec and spec.submodule_search_locations else ([spec.origin] if spec and spec.origin else [])); [shutil.rmtree(p, ignore_errors=True) for p in paths]"
	find src -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.egg-info" -type d -exec rm -rf {} + 2>/dev/null || true

update:
	python -m pip install --no-build-isolation --upgrade --force-reinstall --no-deps .