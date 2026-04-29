FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y gcc && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create directory structure
RUN mkdir -p /app/models /app/logs/audit /app/monitoring /app/results/drift /app/results/performance /app/results/compliance /app/results/tests

# Copy application code and models
COPY api/main.py /app/
COPY models/ /app/models/
COPY monitoring/ /app/monitoring/

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]