FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libegl1 libgl1 libgles2 libgbm1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# CPU-only torch (small image, no CUDA), then the rest of the pinned deps
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
RUN sed -i '/^torch==/d' requirements.txt && pip install --no-cache-dir -r requirements.txt

# FaceLandmarker model asset (not committed: models/ is gitignored)
RUN mkdir -p models && python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', 'models/face_landmarker.task')"

RUN pip install --no-cache-dir transformers==4.57.6 huggingface-hub==0.36.0 opencv-python-headless==4.13.0.92
ENV HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
COPY . .

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
