IMAGE ?= yubi-bond-engine
PY    ?= python3
export PYTHONPATH := src

.PHONY: run local test bench clean

## One command: build container (runs the test suite) and execute the end-to-end demo
run:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE)

## Same pipeline without Docker (needs numpy + pytest from requirements.lock)
local: test
	$(PY) -m bondengine demo --data data --out out

test:
	$(PY) -m pytest -q

bench:
	$(PY) -m bondengine bench --n 10000 --out out

clean:
	rm -rf out data/*.csv .pytest_cache
