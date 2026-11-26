# Use an official Python runtime as base image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive

# Set working directory inside container
WORKDIR /app

# Install system dependencies required by OpenCV and image libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file and install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model weights, scripts, samples, and config
COPY weights/Raven_v2.pt ./weights/
COPY samples/ ./samples/
COPY inference_raven.py .

# Default command runs inference on sample test image
CMD ["python", "inference_raven.py", "--source", "samples/test.jpg", "--weights", "weights/Raven_v2.pt"]
