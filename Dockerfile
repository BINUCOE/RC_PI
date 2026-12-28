# Replication image for RC_PI (reservoir computing for path integration, IROS 2026). CPU only.
#   docker build -t rcpi:demo .
#   docker run --rm --init --network none -e NVIDIA_VISIBLE_DEVICES=void rcpi:demo
# The demo tests the released networks on the bundled recordings (docker/evaluate.py),
# times them against the bundled attractor networks (docker/timing.py) and starts main.py
# on synthetic images as a smoke test (docker/smoke_main.py). docker/variants.py tries other
# units and decoders with the same networks. No training is run.
# Outputs go to $OUT_DIR (default: a new temporary directory).
FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg JAX_PLATFORMS=cpu
WORKDIR /opt/rc_pi
# used by docker/variants.py to patch a temporary copy of the classes
RUN apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# scikit-learn is imported by model/reservoir_mlp.py but missing from requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt scikit-learn==1.8.0 "jax==0.8.1" "jaxlib==0.8.1"
# The released .pkl files were written with reservoirpy 0.3.x and do not load with the pinned 0.4.1
RUN pip install --no-cache-dir reservoirpy==0.3.13.post1
COPY . .
RUN useradd --create-home --uid 1001 demo && chown demo /opt/rc_pi
USER demo
CMD ["bash", "docker/run_demo.sh"]
