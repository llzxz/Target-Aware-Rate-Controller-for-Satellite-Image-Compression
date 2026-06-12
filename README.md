# Target-Aware-Rate-Controller-for-Satellite-Image-Compression

This repository contains an experimental implementation of a target-aware rate control layer built on top of QARV for RGB remote sensing image compression. The goal is to make a learned image codec more suitable for satellite downlink scenarios, where the encoded bitstream must satisfy a prescribed compression-ratio lower bound rather than only achieve a good rate-distortion trade-off.

## Main Idea

Most learned codecs control bitrate indirectly through a Lagrange multiplier, quality factor, or model index. The same parameter can produce different actual file sizes for different remote sensing scenes. This project adds a lightweight encoder-side controller that:

1. uses QARV as a broad variable-rate backbone;
2. chooses a coarse operating point near the target bitrate;
3. measures the actual arithmetic-coded bitstream size;
4. rewrites selected quantized latent symbols toward lower-rate states;
5. re-encodes and checks whether the target compression ratio is satisfied.

The decoder follows the normal QARV decoding path. No rewrite mask or auxiliary side information is required for the `global_target` strategy.
