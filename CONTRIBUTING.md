# Contributing to Myelin

We welcome contributions of all kinds — bug fixes, new features, documentation, tests.

---

## Development Setup

```bash
git clone https://github.com/jalaluddinkhan1/Myelin
cd myelin

# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install in editable mode with all dev dependencies
pip install -e ".[dev,langchain,proxy]"

# Start backend services
docker compose up -d

# Run database migrations
alembic upgrade head
```

---

## Running Tests

```bash
# Unit tests only (no backend required)
pytest tests/ --ignore=tests/integration

# All tests including integration (requires docker compose up)
MYELIN_RUN_INTEGRATION=1 pytest tests/

# With coverage
pytest tests/ --ignore=tests/integration --cov=myelin --cov-report=term-missing
```

---

## Code Quality

All checks must pass before merge:

```bash
# Lint
ruff check myelin/

# Format
ruff format myelin/

# Type check
mypy myelin/
```

---

## Branching

- `main` — stable, always deployable
- `develop` — integration branch for features
- Feature branches: `feature/short-description`
- Fix branches: `fix/short-description`

---

## Commit Style

```
type(scope): short description

Longer explanation if needed.
```

Types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`

Examples:
```
feat(memory): add ShortTermMemory with Redis TTL
fix(router): correct weight normalization after evolution
docs(readme): add LangChain integration example
```

---

## Adding a New Memory Type

1. Add the Pydantic model to `myelin/core/types.py`
2. Add the enum value to `MemoryType`
3. Create `myelin/memory/<type>.py` implementing `MemoryStore`
4. Register in `HybridMemoryFabric.from_config()`
5. Add `_extract_text()` case in `HybridMemoryFabric`
6. Add decay rate in `EbbinghausDecayEngine`
7. Add rendering in `ContextAssembler._format_content()`
8. Add validation in `myelin/core/validation.py`
9. Add Alembic migration if PostgreSQL-backed
10. Add to `myelin/__init__.py` exports
11. Add tests

---

## Adding a New LLM Adapter

1. Create `myelin/adapters/<provider>.py`
2. Implement the `create()` method following the OpenAI adapter pattern:
   - Sanitize messages
   - Query fabric for relevant memories
   - Assemble context
   - Inject into prompt
   - Call the provider API
   - Call `_post_execution()` to write episodic memory
3. Wrap the API call in `adapter_create_span()`
4. Add to `myelin/__init__.py`
5. Add integration test

---

## Release Process

1. Update version in `pyproject.toml` and `myelin/__init__.py`
2. Update `CHANGELOG.md`
3. Create a GitHub Release with tag `v0.x.y`
4. The publish workflow runs automatically
