
.PHONY: install test lint devices run
install:
	python -m pip install -e ".[dev,audio]"
test:
	pytest -q
lint:
	ruff check src tests
devices:
	fretvision devices
run:
	fretvision run --config config/default.yaml
