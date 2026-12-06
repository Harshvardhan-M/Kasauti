# CPU image (CI, API contract tests). Not load-tested on GPU.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY kasauti ./kasauti
RUN pip install --no-cache-dir ".[api,whisper]"
ENV KASAUTI_DEVICE=cpu KASAUTI_COMPUTE=int8 KASAUTI_MODEL=small
EXPOSE 8000
CMD ["uvicorn", "kasauti.api:app", "--host", "0.0.0.0", "--port", "8000"]
