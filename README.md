# Image Watermarking · Early Prototype

This repository contains an early Python implementation of my undergraduate watermarking project. It shows the first embedding experiments and the desktop interface. [View the final thesis demo and evaluation](https://teachmecodepleaz.github.io/#watermarking).

## What works in this snapshot

- Load a host image and embed a **64 × 64** watermark.
- Save the result in color with the March 11 revision.
- Watermark extraction remains incomplete in this version.

## Explore the code

- [AdvancedWatermark.py](AdvancedWatermark.py) contains the watermarking implementation.
- [WatermarkGUI.py](WatermarkGUI.py) provides the desktop interface.
- [pic](pic/) contains image assets.

Use an ASCII-only project path if module installation fails with Chinese characters in the directory name.

## Development history

| Revision | Behavior |
| --- | --- |
| March 6 | Initial embedding produced monochrome output. Extraction was unavailable. |
| March 11 · fixver 1.1 | Fixed the color output issue. Extraction was still unavailable. |

The later thesis evaluated watermark recovery after image distortion. Those results come from a subsequent implementation and cannot be reproduced with this snapshot.
