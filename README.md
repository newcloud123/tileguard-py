# TileGuard

**Catch silent tiled-inference bugs before they ship.**

Large-image and large-latent inference usually relies on tiling. The dangerous part is that a wrong tile grid often does not crash: it just drops the last strip, blends at the wrong stride, or quietly changes the output. TileGuard gives you a small, framework-agnostic harness to detect those failures with plain NumPy arrays or PyTorch tensors.

## Why this exists

Two real bugs found in Hugging Face diffusers during development of this project:

- [diffusers#15454](https://github.com/huggingface/diffusers/pull/15454): MagVIT `tiled_encode` cropped tiles with the full-image latent size instead of the tile stride, so the bottom-right tile was completely lost. Sensitivity: `0.000000` before, `0.212866` after.
- [diffusers#15455](https://github.com/huggingface/diffusers/pull/15455): HunyuanImage refiner VAE mixed latent stride with sample-space cropping, producing `29x29` / `18x18` tensors where `16x16` / `32x32` were expected.

Both were silent. Both are exactly the kind of regression TileGuard is built to catch.

## Install

```bash
pip install -e .
# optional: PyTorch tensor support for real models
pip install -e ".[torch]"
```

## 60-second demo

```bash
tileguard check --demo
```

It builds a smooth synthetic image, runs a correct tiled copy and a buggy implementation that drops the last tile, then prints:

```text
GOOD implementation:
PASS: tiled inference looks correct
  comparison: tiled output matches full output; mae=0, max=0, mismatch=0.00%, nan_mismatch=0
  coverage:   tile grid covers every pixel; holes=0, covered=4096/4096, max_coverage=1
  seam_energy: 0.0159, tiles: 25

BUGGY implementation (last tile dropped):
FAIL: tiled output is not equivalent to full output
  comparison: tiled output differs from full output; mae=..., max=..., mismatch=...
  coverage:   tile grid has uncovered pixels; holes=..., covered=.../4096, max_coverage=...
  seam_energy: ..., tiles: 24
```

Inspect a grid without running a model:

```bash
tileguard spec --shape 22 22 --tile 8 8 --overlap 2 2
```

The last tile is anchored to the edge, which is the key behavior missing from naive `range(0, H, stride)` loops.

## Python API

```python
import numpy as np
from tileguard import TileSpec, check_tiling

x = np.random.RandomState(0).rand(1, 1, 64, 64).astype("float32")
spec = TileSpec((64, 64), tile_size=(16, 16), overlap=(4, 4))
tiles = spec.tiles()

# Your model code. Keep a list of the rectangles it actually processed.
def full_fn(arr):
    return model(arr)

def tiled_fn(arr):
    out = np.zeros_like(arr)
    processed = []
    for tile in tiles:
        ys, xs = tile.slices()
        out[..., ys, xs] = model(arr[..., ys, xs])
        processed.append(tile)
    return out

report = check_tiling(
    full_fn,
    tiled_fn,
    x,
    tile_size=(16, 16),
    overlap=(4, 4),
    observed_tiles=tiles,
)
print(report)
assert report.passed
```

For diffusers-style outputs, TileGuard unwraps `(sample,)`, `{"sample": ...}` and objects with a `.sample` attribute before comparing.

## Limitations of v1

- No bundled diffusers/Ultralytics adapters yet. Use the generic callable interface now; ready-made adapters are on the roadmap.
- `observed_tiles` is optional but strongly recommended. If omitted, TileGuard audits the expected grid only and cannot detect a model that skips tiles.
- Seam energy is a diagnostic by default; pass `max_seam_energy=...` to make it a hard gate.
- v1 targets 2-D spatial outputs. Video/latent time axes will be added in 0.2.

## Roadmap

See [ROADMAP.md](ROADMAP.md). The short version:

1. `0.1` grid math, coverage, output equivalence, CLI demo.
2. `0.2` diffusers VAE adapter and 3-D/latent support.
3. `0.3` Ultralytics / supervision slicing adapters.
4. `0.4` batch invariance and backend parity checks, CI badge.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please include a failing synthetic reproducer with every tiling fix; that is the fastest way to get a change reviewed.

## License

MIT
