# Roadmap

TileGuard is intentionally small. Each release should make one kind of silent inference bug impossible to miss.

## v0.1 - grid correctness (current)

- [x] `TileSpec` with edge-anchored last tile
- [x] coverage audit with observed tile rectangles
- [x] full vs tiled output comparison
- [x] seam-energy diagnostic
- [x] CLI demo and grid printer
- [x] CPU-only test suite

## v0.2 - diffusion adapters

- [x] `DiffusersVAEChecker` for `decode` / `tiled_decode` and `encode` / `tiled_encode`
- [x] Regression fixtures from diffusers#15454 and #15455 (CPU-only, NumPy)
- [ ] latent-space `output_shape` helper so non-square downsampling is explicit
- [ ] 3-D grid support for video VAEs

## v0.3 - vision adapters

- [ ] Ultralytics segmentation mask tile checker
- [ ] supervision `InferenceSlicer` checker, including batch-size mode
- [ ] bbox-local mask crop equivalence helper based on real YOLO inference patterns

## v0.4 - invariance and CI

- [ ] batch-size invariance check
- [ ] CPU / MPS / CUDA backend parity report
- [ ] GitHub Action: `tileguard/action` with a status badge
- [ ] JUnit XML output for upstream CI integration

## Non-goals

- Training, weight download and model hosting.
- GPU kernel benchmarking; use dedicated profilers for that.
- Automatic patching of upstream libraries.

## Issue template for proposed checks

Every new check should answer:

1. What silent failure does it detect?
2. What is the smallest synthetic reproducer?
3. What signal proves the failure (`mae`, `holes`, `shape`, `seam_energy`, ...)?
4. Which upstream issue/PR motivated it?
