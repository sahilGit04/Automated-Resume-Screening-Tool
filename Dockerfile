FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt tabulate

# Copy project files
COPY . .

# Expose Streamlit public port
EXPOSE 7860

# Make start script executable
RUN chmod +x start.sh

CMD ["./start.sh"]
