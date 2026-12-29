# Replication image for kb-pbd (IROS 2024, DOI 10.1109/IROS58592.2024.10802511). CPU only, no training.
# Build: docker build -t osrr/kb-pbd__kb-pbd:demo .
# Run:   docker run --rm --init --network none osrr/kb-pbd__kb-pbd:demo
#        add -v "$PWD/out:/out" -e OUT_DIR=/out to keep the CSV files and the figure (out must be writable by uid 1001)
FROM python:3.10-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends default-jre-headless \
 && rm -rf /var/lib/apt/lists/*

# TensorFlow 2.11 is the version that wrote grasp_recognition_lstm.h5
COPY docker/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir -r /opt/requirements.txt

COPY . /opt/kb-pbd
RUN useradd --uid 1001 --create-home demo
ENV TF_CPP_MIN_LOG_LEVEL=3 CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/mpl
WORKDIR /opt/kb-pbd
USER demo
CMD ["bash", "docker/run_demo.sh"]
