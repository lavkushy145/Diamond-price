FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY application.py .
COPY templates/ templates/
RUN useradd --create-home --uid 10001 appuser
USER appuser
ENV DIAMOND_MODEL=/models/model.joblib
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "2", "application:app"]
