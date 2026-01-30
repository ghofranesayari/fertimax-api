IMAGE_NAME = mlops-standard:v1
PWD := $(shell pwd)

build:
	@echo "🏗️  Building Docker Image..."
	docker build -t $(IMAGE_NAME) .

train:
	@echo "🚀 Training Model..."
	docker run --rm \
		-v $(PWD)/src:/app/src \
		-v $(PWD)/artifacts:/app/artifacts \
		$(IMAGE_NAME) \
		python src/train.py \
		--input /app/src/matrice2-propre_FERTIMAX_2025_finale.xlsx \
		--output /app/artifacts

# NEW SECTION: PREDICT
predict:
	@echo "🔮 Running Prediction..."
	docker run --rm \
		-v $(PWD)/src:/app/src \
		-v $(PWD)/artifacts:/app/artifacts \
		$(IMAGE_NAME) \
		python src/predict.py \
		--input /app/src/matrice2-propre_FERTIMAX_2025_finale.xlsx \
		--artifacts /app/artifacts \
		--output /app/artifacts/final_report.csv
	@echo "✅ Check 'src/artifacts/final_report.csv' for results!"

shell:
	@echo "🐚 Entering Container Shell..."
	docker run --rm -it \
		-v $(PWD)/src:/app/src \
		-v $(PWD)/artifacts:/app/artifacts \
		$(IMAGE_NAME) \
		/bin/bash
#added this  when building the API
serve:
	@echo "🌍 Starting API Server..."
	docker run --rm \
		-p 8000:8000 \
		-v $(PWD)/src:/app/src \
		-v $(PWD)/artifacts:/app/artifacts \
		$(IMAGE_NAME) \
		uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
