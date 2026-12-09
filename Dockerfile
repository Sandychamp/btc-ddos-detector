FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# trained models are committed in models/; retrain with: docker run ... python scripts/train.py
EXPOSE 8501 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
