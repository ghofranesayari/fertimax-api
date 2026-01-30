# 1. Base Image: Use a lightweight, official Python runtime (Debian-based)
FROM python:3.9-slim

# 2. Set Environment Variables
# PYTHONDONTWRITEBYTECODE: Prevents Python from writing .pyc files to disk
# PYTHONUNBUFFERED: Ensures logs are piped to Docker console immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. Work Directory: Create the "home" folder inside the container
WORKDIR /app

# 4. Install Dependencies
# We copy ONLY requirements first to leverage Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy Code
# We copy the source code and config into the container
COPY src/ src/
COPY config/ config/

# 6. Default Command
# When the container starts, it runs this command automatically
CMD ["python", "src/train.py", "--config", "config/config.yaml"]
