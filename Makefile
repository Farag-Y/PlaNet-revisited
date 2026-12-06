.PHONY: train test play lint train-vast r2-cleanup

train:
	@uv run python main.py $(ARGS)

test:
	@uv run python main.py test=true $(ARGS)

play:
	@uv run python play.py $(ARGS)

lint:
	@uv run ruff format .
	@uv run ruff check --fix .

train-vast:
	@uv run --group vastai python scripts/train_vastai.py $(ARGS)

r2-cleanup:
	@uv run python scripts/r2_cleanup.py $(ARGS)
