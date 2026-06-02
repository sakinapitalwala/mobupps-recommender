IMAGE  := mobupps-recommender
PORT   := 8000
DATA   := $(PWD)/data

.PHONY: build run test eval

## build — build the Docker image
build:
	docker build -t $(IMAGE) .

## run — start the service (data/ must exist at $(DATA))
run:
	docker run --rm \
		-p $(PORT):8000 \
		-v "$(DATA):/data" \
		$(IMAGE)

## test — run the test suite (no Docker needed)
test:
	pytest tests/ -v

## eval — offline evaluation using the provided evaluate.py script
eval:
	python -c "\
import sys; sys.path.insert(0, '.'); \
from scripts.evaluate import evaluate, load_test_split; \
from src.data_loader import load_data; \
from src.recommender import HybridRecommender; \
interactions, apps, users = load_data('data'); \
train_df, test_df = load_test_split('data/interactions.csv'); \
rec = HybridRecommender(); \
rec.fit(train_df, apps_df=apps, users_df=users); \
evaluate(rec, test_df, k=10)"
