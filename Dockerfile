FROM rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_2.3.0
WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN pip install --no-cache-dir -e .
CMD ["python", "benchmark.py"]
