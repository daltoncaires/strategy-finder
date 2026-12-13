PYTHON ?= .venv/bin/python
COMPOSE ?= $(shell if docker compose version >/dev/null 2>&1; then echo "docker compose"; elif command -v docker-compose >/dev/null 2>&1; then echo "docker-compose"; fi)
DB_URL ?= postgresql+asyncpg://postgres:postgres@localhost:55432/strategy_finder_test

.PHONY: check-docker db-up db-down db-logs test test-integration coverage coverage-full verify

check-docker:
	@docker info >/dev/null 2>&1 || { \
		echo "ERRO: sem acesso ao daemon Docker."; \
		echo "Rode: sudo usermod -aG docker $$USER && newgrp docker"; \
		exit 1; \
	}
	@test -n "$(COMPOSE)" || { \
		echo "ERRO: Docker Compose não encontrado."; \
		echo "Debian/Ubuntu: sudo apt-get install -y docker-compose"; \
		exit 1; \
	}

db-up: check-docker
	$(COMPOSE) up -d --wait postgres

db-down: check-docker
	$(COMPOSE) down

db-logs: check-docker
	$(COMPOSE) logs -f postgres

test:
	$(PYTHON) -m pytest -q

test-integration: db-up
	STRATEGY_FINDER_TEST_DB_URL='$(DB_URL)' $(PYTHON) -m pytest -q tests/integration/test_postgres_repo_live.py

coverage:
	$(PYTHON) -m pytest --cov=strategy_finder --cov-report=term-missing -q

coverage-full: db-up
	STRATEGY_FINDER_TEST_DB_URL='$(DB_URL)' $(PYTHON) -m pytest --cov=strategy_finder --cov-report=term-missing -q

verify:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src/strategy_finder
	$(PYTHON) -m bandit -r src/strategy_finder -q
	$(PYTHON) -m pytest -q
