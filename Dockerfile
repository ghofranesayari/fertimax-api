# 1. Base Image
FROM python:3.9-slim

# 2. Set Environment Variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. Work Directory
WORKDIR /app

# 4. Install Dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy Code AND Artifacts
# We use "COPY . ." to copy EVERYTHING (src, config, AND artifacts)
# This ensures your trained model is actually inside the container.
COPY . .

# 6. Port for Render
EXPOSE 10000

# 7. Default Command: Start the API
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "10000"]
