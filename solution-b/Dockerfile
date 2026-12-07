# The environment every number in results.md was produced with (same versions as requirements.txt).
# Build once, from the solution-b folder:   docker build -t ntl-sklearn .
FROM python:3.12.16-slim
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
WORKDIR /work
