FROM python:3.11-slim

WORKDIR /app

# Build arguments for pip repository configuration.
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_TRUSTED_HOST=files.pythonhosted.org
ARG PIP_EXTRA_INDEX_URL=

# Install Python dependencies
COPY requirements.txt ./requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
        --index-url "${PIP_INDEX_URL}" \
        ${PIP_EXTRA_INDEX_URL:+--extra-index-url "${PIP_EXTRA_INDEX_URL}"} \
        --trusted-host "${PIP_TRUSTED_HOST}" \
        -r requirements.txt

# Copy application code
COPY app ./app
# Copy data used to build the local knowledge base
COPY data ./data
# Copy static UI
COPY frontend ./frontend
COPY AI_RULES.md ./AI_RULES.md

# Expose the port FastAPI will run on
EXPOSE 8000

# Command to run the service
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
