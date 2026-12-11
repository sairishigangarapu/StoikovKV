# Multi-Stage Zero-Python Rust Build for StoikovKV 2.0
FROM rust:1.85-slim-bookworm AS builder

WORKDIR /build
COPY Cargo.toml Cargo.lock* ./
COPY crates ./crates

RUN cargo build --release --bin stoikov

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 10001 -m stoikov

WORKDIR /app
COPY --from=builder /build/target/release/stoikov /usr/local/bin/stoikov

RUN mkdir -p /var/lib/stoikov/wal && chown -R stoikov:stoikov /var/lib/stoikov
USER stoikov

EXPOSE 8000
ENV STOIKOV_HOST=0.0.0.0
ENV STOIKOV_WAL_DIR=/var/lib/stoikov/wal

ENTRYPOINT ["/usr/local/bin/stoikov"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000", "--wal-dir", "/var/lib/stoikov/wal"]
