FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py db.py features.py ./
# Optional: include a pre-trained model in the image
# COPY models ./models
ENV MODEL_PATH=/app/models/respiratory_xgb.joblib
EXPOSE 8000
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
