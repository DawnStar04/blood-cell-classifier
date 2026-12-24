# Run bloodcells.export_onnx first: the image includes artifacts/model_int8.onnx.
FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY bloodcells/ bloodcells/
COPY api/ api/
COPY artifacts/model_int8.onnx artifacts/model_int8.onnx
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
