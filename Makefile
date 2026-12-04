.PHONY: install run test eval

install:
	pip install -e ".[dev]"

run:
	python scripts/run_realtime.py --config config/default.yaml

offline:
	python scripts/run_offline.py --recording data/recordings/ultima_sesion

test:
	pytest tests/ -v

eval:
	python scripts/evaluate.py --predictions data/output --gt data/annotations
