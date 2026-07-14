FROM gcc:13 AS builder
WORKDIR /build
COPY . .
RUN mkdir -p build && cd build && cmake .. && make -j$(nproc)

FROM debian:bookworm-slim
COPY --from=builder /build/build/saraswati_gateway /usr/local/bin/
CMD ["saraswati_gateway"]
