FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WIKIBENCH_COLOR=0 \
    WIKIBENCH_VIZ=0

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p cache results

ENTRYPOINT ["python"]
CMD ["wikibench_ollama_harness.py", "--help"]
