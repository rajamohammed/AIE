#  FastAPI API image (main.py)
#
# Build:  docker build -t week1-api .
# Run:    docker run --rm -p 8000:8000 -e OPENAI_API_KEY=sk-... week1-api
#
# The key is passed at runtime, never baked into the image.
# Cloud Run sets PORT itself; locally it falls back to 8000.

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}", "streamlit run demo_page.py"]
