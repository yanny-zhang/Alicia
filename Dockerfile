FROM mambaorg/micromamba:2.10.0 AS base

# Match the usual workspace owner in Codespaces.
USER root
ENV MAMBA_USER_ID=1000 MAMBA_USER_GID=1000
RUN groupmod -g 1000 mambauser && usermod -u 1000 -g 1000 mambauser
USER mambauser
ENV PATH="/opt/conda/bin:${PATH}" MAMBA_USE_SHARDED_REPODATA=false

COPY environment.yml /tmp/environment.yml
RUN sed '/^  - pip:$/,$d' /tmp/environment.yml > /tmp/dependencies.yml

# Codespaces installs the editable checkout after mounting the workspace.
FROM base AS development
RUN --mount=type=cache,id=alicia-linux-64,target=/opt/conda/pkgs,uid=1000,gid=1000,sharing=locked \
    micromamba install -y -n base -f /tmp/dependencies.yml 'pytorch=*=cpu*' 'setuptools>=77' wheel git
WORKDIR /workspaces

# The runtime gets PyTorch from the Linux x86-64 wheel in requirements.txt.
FROM base AS dependencies
RUN --mount=type=cache,id=alicia-linux-64,target=/opt/conda/pkgs,uid=1000,gid=1000,sharing=locked <<'INSTALL'
set -eu
sed '/^  - pytorch=/d; /^  - cxx-compiler$/d' /tmp/dependencies.yml > /tmp/runtime.yml
micromamba install -y -n base -f /tmp/runtime.yml 'setuptools>=77' wheel

# Keep dependency notices in the image even when the package cache is unmounted.
python - <<'PY'
import json
import shutil
from pathlib import Path

prefix = Path("/opt/conda")
for record in (prefix / "conda-meta").glob("*.json"):
    source = Path(json.loads(record.read_text())["link"]["source"]) / "info/licenses"
    if source.is_dir():
        shutil.copytree(source, prefix / "share/licenses" / record.stem)
PY
INSTALL

FROM dependencies AS runtime
COPY requirements.txt /tmp/requirements.txt
# The pinned PyPI wheel supports both CPU and CUDA. Building does not require a GPU.
RUN --mount=type=secret,id=pip_conf,target=/etc/pip.conf,uid=1000 \
    python -m pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt && \
    python -c 'import torch; assert torch.version.cuda == "12.8", torch.__version__'

RUN --mount=type=bind,target=/source \
    cp -R /source /tmp/alicia-build && \
    cd /tmp/alicia-build && \
    micromamba run -n base python -m pip install --no-deps --no-build-isolation --no-cache-dir . && \
    cd /tmp && rm -rf /tmp/alicia-build && \
    alicia --version && python -m pip check

WORKDIR /work
ENTRYPOINT ["alicia"]
CMD ["--help"]
