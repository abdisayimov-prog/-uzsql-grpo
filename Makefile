.PHONY: setup db test lint eval serve gradio bot

setup:
	pip install -e ".[dev]"

db:
	python -m src.data.build_business_dbs

test:
	pytest

lint:
	ruff check src tests bot

eval:
	python -m src.eval.evaluate --model-backend mock --gold-path data/gold_eval.jsonl --report-path reports/mock_eval.json

serve:
	uvicorn src.serving.api:app --host 0.0.0.0 --port 8000 --reload

gradio:
	python -m src.serving.gradio_app

bot:
	python -m bot.telegram_bot
