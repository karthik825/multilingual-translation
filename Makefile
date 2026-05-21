.PHONY: install prep train eval serve docker

install:
	pip install -r requirements.txt

prep:
	python src/data_prep.py --input data/raw --output data/prepared

train:
	python src/train_lora.py \
		--train data/prepared/train.parquet \
		--val   data/prepared/val.parquet \
		--output-dir checkpoints/lora-r8 \
		--lora-r 8 --epochs 3

eval:
	python src/evaluate.py --checkpoint checkpoints/lora-r8 --test data/prepared/test.parquet

serve:
	uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload

docker:
	docker build -t mt-service .
	docker run --gpus all -p 8000:8000 mt-service
