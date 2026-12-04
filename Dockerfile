# Start with a lightweight Linux image containing Python 3.11.
FROM python:3.11-slim

# Configure Python output and limit CPU-heavy numerical operations.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2

# Set the working directory for the CarryCheck application.
WORKDIR /app

# Install Linux libraries required by OpenCV and PyTorch.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
        libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Copy the dependency list before the application source code.
COPY requirements.txt .

# Install CPU-based PyTorch and the remaining Python dependencies.
RUN python -m pip install --no-cache-dir \
        torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install --no-cache-dir \
        -r requirements.txt

# Create a non-root user and a writable directory for OCR model files.
RUN useradd --create-home --uid 10001 carrycheck && \
    mkdir -p /home/carrycheck/.EasyOCR && \
    chown -R carrycheck:carrycheck /home/carrycheck/.EasyOCR

# Set the home directory used by EasyOCR for model storage.
ENV HOME=/home/carrycheck

# Copy the application modules without including private credentials.
COPY --chown=carrycheck:carrycheck \
    bot.py parser.py scoring.py ./

# Run CarryCheck using the restricted application user.
USER carrycheck

# Launch the Discord bot when the container starts.
CMD ["python", "-u", "bot.py"]