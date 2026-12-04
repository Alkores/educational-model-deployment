FROM python:3.13-slim
LABEL org.opencontainers.image.title="Educational Wine and Housing ML Labs" \
      org.opencontainers.image.description="Учебные практики 11–13: Wine inference and regional housing cascade. Not for production." \
      org.opencontainers.image.source="https://github.com/Alkores/educational-model-deployment" \
      org.opencontainers.image.licenses="MIT" \
      io.educational.project="model-deployment-course"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 student
COPY --chown=student:student app.py inference.py sample.csv housing_app.py housing_inference.py housing_sample.csv ./
COPY --chown=student:student artifacts ./artifacts
COPY --chown=student:student .streamlit/config.toml ./.streamlit/config.toml
USER student
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3)"
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true","--server.maxUploadSize=2"]
