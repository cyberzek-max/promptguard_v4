# 15-commit plan for PromptGuard

Run these from the **project root** (directory containing `main.py`). Do not commit `.env` or `.venv/`.

---

## Commit 1: Project scaffold

```bash
git add .gitignore requirements.txt
git commit -m "chore: add project scaffold (.gitignore, requirements.txt)"
```

---

## Commit 2: Configuration

```bash
git add config.py .env.example
git commit -m "feat: add config with pydantic-settings and .env.example"
```

---

## Commit 3: Regex detection engine

```bash
git add detection/regex_engine.py
git commit -m "feat: add regex engine with normalization and kill-chain rules"
```

---

## Commit 4: Detection package

```bash
git add detection/__init__.py
git commit -m "feat: add detection package exports"
```

---

## Commit 5: Session manager

```bash
git add session/__init__.py session/manager.py
git commit -m "feat: add session manager with Redis and in-memory fallback"
```

---

## Commit 6: Prompt hardener

```bash
git add hardener/__init__.py hardener/prompt_hardener.py
git commit -m "feat: add prompt hardener with score-based XML wrapping"
```

---

## Commit 7: ML classifier

```bash
git add detection/ml_classifier.py
git commit -m "feat: add custom DistilBERT ML classifier for injection detection"
```

---

## Commit 8: LLM judge

```bash
git add detection/llm_judge.py
git commit -m "feat: add LLM judge for borderline scores (Groq)"
```

---

## Commit 9: Detection pipeline

```bash
git add detection/pipeline.py
git commit -m "feat: add detection pipeline with score fusion and session accumulation"
```

---

## Commit 10: FastAPI application

```bash
git add main.py
git commit -m "feat: add FastAPI app with proxy and dashboard endpoints"
```

---

## Commit 11: Dashboard UI

```bash
git add dashboard/static/index.html
git commit -m "feat: add dashboard UI for events and stats"
```

---

## Commit 12: Multi-turn tests

```bash
git add tests/test_multiturn.py
git commit -m "test: add multi-turn attack scenario test suite"
```

---

## Commit 13: Dataset and dataset test

```bash
git add tests/test_dataset.py tests/dataset.jsonl
git commit -m "test: add dataset evaluation script and dataset.jsonl"
```

---

## Commit 14: Dataset generator (optional)

```bash
git add tests/dataset_generator.py
git commit -m "test: add dataset generator for evaluation samples"
```

---

## Commit 15: Documentation

```bash
git add README.md
git commit -m "docs: add README with architecture, pipeline, and test results"
```

---

## Optional: Docker

If you want Docker in the 15 commits, fold it into one step and drop the dataset generator commit, or add a 16th:

```bash
git add Dockerfile docker-compose.yml
git commit -m "chore: add Dockerfile and docker-compose"
```

---

## One-shot script (from project root)

```bash
cd /home/cyberzek/killguard/promptguard

git add .gitignore requirements.txt
git commit -m "chore: add project scaffold (.gitignore, requirements.txt)"

git add config.py .env.example
git commit -m "feat: add config with pydantic-settings and .env.example"

git add detection/regex_engine.py
git commit -m "feat: add regex engine with normalization and kill-chain rules"

git add detection/__init__.py
git commit -m "feat: add detection package exports"

git add session/__init__.py session/manager.py
git commit -m "feat: add session manager with Redis and in-memory fallback"

git add hardener/__init__.py hardener/prompt_hardener.py
git commit -m "feat: add prompt hardener with score-based XML wrapping"

git add detection/ml_classifier.py
git commit -m "feat: add custom DistilBERT ML classifier for injection detection"

git add detection/llm_judge.py
git commit -m "feat: add LLM judge for borderline scores (Groq)"

git add detection/pipeline.py
git commit -m "feat: add detection pipeline with score fusion and session accumulation"

git add main.py
git commit -m "feat: add FastAPI app with proxy and dashboard endpoints"

git add dashboard/static/index.html
git commit -m "feat: add dashboard UI for events and stats"

git add tests/test_multiturn.py
git commit -m "test: add multi-turn attack scenario test suite"

git add tests/test_dataset.py tests/dataset.jsonl
git commit -m "test: add dataset evaluation script and dataset.jsonl"

git add tests/dataset_generator.py
git commit -m "test: add dataset generator for evaluation samples"

git add README.md
git commit -m "docs: add README with architecture, pipeline, and test results"

git add Dockerfile docker-compose.yml
git commit -m "chore: add Dockerfile and docker-compose"
```

**Note:** If the repo already has commits, run `git status` first and ensure `.env` and `.venv/` are in `.gitignore` so they are never added.
