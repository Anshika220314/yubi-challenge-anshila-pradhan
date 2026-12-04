IMAGE_NAME := yubi-bond-engine
IMAGE_TAG := 1.0.0
TEST_IMAGE := $(IMAGE_NAME)-test:$(IMAGE_TAG)
PROD_IMAGE := $(IMAGE_NAME):$(IMAGE_TAG)

.PHONY: build run serve test test-local run-local clean

build:
	docker build --target runtime -t $(PROD_IMAGE) .

run: build
	docker run --rm $(PROD_IMAGE) evaluate --data-dir data

serve: build
	docker run --rm -p 8000:8000 $(PROD_IMAGE) serve --host 0.0.0.0 --port 8000 --data-dir data

test:
	docker build --target test -t $(TEST_IMAGE) .
	docker run --rm $(TEST_IMAGE)

run-local:
	.venv/bin/python -m bond_engine evaluate --data-dir data

test-local:
	.venv/bin/pytest -v

clean:
	rm -rf build dist *.egg-info .pytest_cache .hypothesis
