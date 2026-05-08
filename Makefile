.PHONY: install index eval test api ui docker-up clean

install:
	pip install -r requirements.txt

index:
	python -m scripts.build_index

eval:
	python -m scripts.run_eval

test:
	pytest -v -k "not integration"

test-all:
	pytest -v

api:
	uvicorn app.api:app --reload --port 8000

ui:
	streamlit run app/ui/streamlit_app.py

docker-up:
	docker compose -f docker/docker-compose.yml up --build

clean:
	rm -rf data/indices data/eval/results.json data/audit.log
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
