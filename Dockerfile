# OpenRDP docker container
# Bradley R. Jones
#
# To build:
# docker build -t openrdp .
#
# To run:
# cat alignment.fasta | docker run -i --rm openrdp > output.csv
#
# You may need to use sudo

# ---- builder: compiles openrdp (incl. its optional Rust/PyO3 extension)
# into a wheel. Only the specific paths needed to build are copied in (not
# the whole build context), so host-only artifacts such as a macOS .venv/
# or a previously-built openrdp/*.so can never leak into the image, no
# matter what a local .dockerignore does or doesn't exclude.
FROM python:3.12-slim AS builder

WORKDIR /build

# Rust toolchain: required to build openrdp's optional PyO3 extension (see
# the "Rust backend" section of README.md). `build-essential` supplies the C
# linker that cargo/rustc invoke; `curl` fetches the official rustup
# installer. 3Seq and GENECONV are clean-room Python/Rust re-implementations
# with no external binary dependency, so nothing needs to be built for them.
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential curl && \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && \
    rm -rf /var/lib/apt/lists/*
ENV PATH="/root/.cargo/bin:${PATH}"

COPY pyproject.toml setup.py Cargo.toml Cargo.lock LICENSE README.md ./
COPY src ./src
COPY openrdp ./openrdp
RUN find . -name "*.so" -delete
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 wheel --no-cache-dir --no-deps -w /wheels .

# ---- runtime: no Rust toolchain, no leftover source tree -- just the wheel
# that was just built, so there is nothing that could shadow it.
FROM python:3.12-slim

WORKDIR /app

COPY --from=builder /wheels/*.whl /tmp/
RUN pip3 install --no-cache-dir /tmp/*.whl && rm -f /tmp/*.whl
COPY docker/docker.cfg /app/cfg.ini

# driver script
# modify docker/docker.cfg to your liking (and rebuild the image)
# add "-m ..." to restrict methods used
RUN echo 'cat - > /app/in.fa && openrdp /app/in.fa --outfile=/app/out.csv --cfg=/app/cfg.ini 1>&2 && cat /app/out.csv' > /app/driver.sh

ENTRYPOINT ["bash", "/app/driver.sh"]

