.PHONY: install up down logs init-db test

install:
	pip install -e ".[dev]"

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f neo4j

init-db:
	python scripts/init_db.py

test:
	pytest -q
