TOKENIZER_DIR := ".tokenizers"

# Ungated mirror of Meta's Llama 3.2 tokenizer. meta-llama/* needs an accepted
# licence and an auth token; this repo publishes the identical vocabulary file
# without either, so a fresh clone needs no Hugging Face account.
LLAMA_TOKENIZER_URL := "https://huggingface.co/unsloth/Llama-3.2-3B-Instruct/resolve/main/tokenizer.json"

install: && fetch-tokenizers
  uv sync

# Vocabularies are downloaded, not vendored: the Llama file alone is 17 MB.
# Once fetched, every count runs offline.
fetch-tokenizers:
  #!/usr/bin/env bash
  set -euo pipefail
  mkdir -p {{TOKENIZER_DIR}}
  if [ -f "{{TOKENIZER_DIR}}/llama-3.2.tokenizer.json" ]; then
    echo "llama-3.2.tokenizer.json already present"
  else
    echo "fetching llama-3.2.tokenizer.json (~17MB)..."
    curl -fsSL -o "{{TOKENIZER_DIR}}/llama-3.2.tokenizer.json" "{{LLAMA_TOKENIZER_URL}}"
  fi
  # Warm tiktoken's cache too, so the test suite never reaches the network.
  uv run python -c "
  from pathlib import Path
  from src.services.counting.openai import use_cache_dir
  import tiktoken
  use_cache_dir(Path('{{TOKENIZER_DIR}}/tiktoken'))
  for name in ('o200k_base', 'cl100k_base'):
      tiktoken.get_encoding(name)
      print(f'cached {name}')
  "

dev:
  uv run python -m src.runserver

# Start Postgres and wait for it to actually accept connections.
db-up:
  docker compose up -d --wait postgres

db-down:
  docker compose down

# Apply migrations to the database in Settings.
migrate:
  uv run alembic upgrade head

# Generate a migration from the models. Always read what it produced before
# committing it: autogenerate misses column type changes and renames.
migration name:
  uv run alembic revision --autogenerate -m "{{name}}"

db-shell:
  docker compose exec postgres psql -U postgres

check-codestyle:
  uv run ruff check src tests
  uv run ruff format --check src tests
  uv run ty check src

codestyle:
  uv run ruff check --fix src tests
  uv run ruff format src tests

# Fast suite: no network, no database, no Ollama.
test:
  uv run pytest tests -m "not integration"

# Everything that touches something real. Needs Ollama and Postgres running.
test-integration:
  uv run pytest tests -m integration -v

# Count the same prompts locally and on a live model, and print the error.
validate:
  uv run python -m tests.validate_counts

kill port:
  kill $(lsof -ti :{{port}})
