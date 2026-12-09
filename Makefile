.PHONY: install data train tune test app api predict

install:
	pip install -r requirements.txt

data:
	python scripts/generate_data.py --samples 100000

train:
	python scripts/train.py

tune:
	python scripts/tune.py && python scripts/train.py --hparams reports/best_hparams.json

test:
	pytest -q

app:
	streamlit run app/streamlit_app.py

api:
	uvicorn app.api:app --reload

predict:
	python scripts/predict.py data/sample_transactions.csv --model hybrid
