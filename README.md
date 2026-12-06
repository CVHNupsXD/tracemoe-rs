# `tracemoe-rs`

> [!CAUTION]
> This project was **vibe-coded with Gemini 4 Neon** for my own personal media server usage. Use at your own risk, and review the code and network boundaries before exposing it to any untrusted or public network.

Safe (`#![forbid(unsafe_code)]`) Rust anime scene search engine using 33-D MPEG-7 Color Layout Descriptors (CLD), built specifically for **[soruly/trace.moe-database-dump](https://huggingface.co/datasets/soruly/trace.moe-database-dump)**.

> [!IMPORTANT]
> Works **only** with the official **[soruly/trace.moe-database-dump](https://huggingface.co/datasets/soruly/trace.moe-database-dump)** PostgreSQL `.sql.zst` dump (`COPY public.files`), not raw video files or other schemas.

Single ~6 MB zero-daemon binary (`0%` idle CPU). Indexes the full `2026-10.sql.zst` dataset (`116,377` videos, `3.78B` frames → `832.6M` spans, `27.9 GiB` on disk) in ~34 min on a 4-core laptop with `99.5%` Recall@1 (`100%` Recall@10):

| Mode | RAM | p50 Latency | Startup |
|---|---:|---:|---|
| `disk` *(default)* | `~10 MB` (`~12 MB` RSS) | `~52 ms` | Instant |
| `ram` | `6.2 GiB` | `~33 ms` | Preloads PQ codes |

## Build

```bash
cargo build --release                 # Local CPU-optimized (-C target-cpu=native)
RUSTFLAGS="" cargo build --release    # Portable binary across CPUs
```

## CLI

| Command | Options & Defaults | Purpose |
|---|---|---|
| `build` | `--dump <PATH> --out <PATH>` | Build `.tmidx` from `.sql.zst` dump |
| `search` | `<IMAGE> --index <PATH> [--cut-borders 0\|1\|2 (2)] [--storage-mode disk\|ram (disk)] [--flip] [--anilist-id <ID>] [--json]` | Offline screenshot search |
| `serve` | `[--index <PATH>] [--bind <ADDR> (127.0.0.1:8085)] [--secret <STR>] [--storage-mode disk\|ram (disk)] [--upstream-vector-url <URL>]` | Start HTTP API server |
| `inspect` | `<IMAGE> [--cut-borders 0\|1\|2 (2)] [--compare-live] [--json]` | Extract 33-D CLD & 21B hash |
| `compare` | `<IMAGE_A> <IMAGE_B> [--cut-borders 0\|1\|2 (1)]` | Compare two screenshots (L2², similarity, flip) |
| `bench` | `[--index <PATH>] [--queries <N> (200)]` | Run CPU bench or verify recall/latency on a `.tmidx` |

`serve` environment variables: `TRACEMOE_INDEX_DIR`, `TRACEMOE_SECRET`, `TRACEMOE_STORAGE_MODE`, `TRACEMOE_UPSTREAM_VECTOR_URL`.

```bash
./target/release/tracemoe-rs build --dump 2026-10.sql.zst --out ./anime.tmidx
./target/release/tracemoe-rs search screenshot.png --index ./anime.tmidx --cut-borders 2 --flip
./target/release/tracemoe-rs serve --index ./anime.tmidx --bind 0.0.0.0:8085 --secret my-secret
./target/release/tracemoe-rs inspect screenshot.png --compare-live
./target/release/tracemoe-rs compare frame_a.png frame_b.png
./target/release/tracemoe-rs bench --index ./anime.tmidx --queries 200
```

## HTTP API

When `--secret` / `TRACEMOE_SECRET` is set, `/search` and `/extract` require `X-TraceMoe-Secret: <secret>` or `x-api-key: <secret>` (`401` otherwise).

- `GET /health` — Health & index stats (`status`, `mode`, `version`, `stats`).
- `POST /search?cutBorders=2&anilistID=...` — Search by raw image body (`png`, `jpeg`, `webp`, `gif`, `bmp`).
- `POST /extract?cutBorders=2` — Extract 33-D CLD vector, `hash`, `flippedHash`, and `acEnergy`.

```bash
curl -X POST "http://127.0.0.1:8085/search?cutBorders=2" \
  -H "X-TraceMoe-Secret: my-secret" \
  -H "Content-Type: image/png" \
  --data-binary @screenshot.png
```

## Examples

```bash
cargo run --example library_usage [-- ./anime.tmidx screenshot.png disk]
cargo run --example http_api_client [-- http://127.0.0.1:8085 screenshot.png my-secret]
```

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
