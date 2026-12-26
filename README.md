# Filunexa model packs

This repository holds only the optional on-device search model that the Filunexa app downloads
when a user turns on Advanced Smart Search. It contains no app source code.

The model files are attached to GitHub releases, not committed. Each release is one model pack
version. Released files are never replaced: a changed file gets a new release.

## Current pack: `siglip2-b32-256-h32` version 1

Release tag: `siglip2-b32-256-h32-v1`

| File | Bytes | SHA-256 |
|---|---|---|
| `vision_model_w8.onnx` | 115,653,096 | `6d9e3228af10715d04e970b1e184a36e6c1cf6bd4962c2c1189dedf6dddffd0a` |
| `text_model_h32.onnx` | 185,510,252 | `0fd6fbccb4dc8c1984555c6cad93b24b7884e89fee244989248bc08e5a1a69c3` |
| `tokenizer.json` | 34,363,039 | `cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322` |

Total download: 335,526,387 bytes. `manifest.json` describes the same files for programs, and
`SHA256SUMS` can be checked with `shasum -a 256 -c SHA256SUMS`. The app checks every file
against these hashes before it keeps it.

## What the model is

SigLIP 2 Base, patch size 32, 256×256 input, by Google
([google/siglip2-base-patch32-256](https://huggingface.co/google/siglip2-base-patch32-256)),
licensed under the Apache License 2.0. It maps photos and search text to the same 768-number
vectors, so photos can be found by what they show, in many languages, entirely on the device.

- `vision_model_w8.onnx` (the photo half) is the 8-bit ONNX conversion published as
  [wilwil2468/siglip2-base-patch32-256-ONNX-w8](https://huggingface.co/wilwil2468/siglip2-base-patch32-256-ONNX-w8)
  (Apache 2.0), revision `02ef4fc5ddd9b8c76b4bcb1bb7679cd678dff5cd`, unchanged.
- `text_model_h32.onnx` (the text half) was **modified**: it is quantised to 4 bits by the
  scripts in `build/`. See `MODIFICATIONS.md`.
- `tokenizer.json` is Google's file, unchanged (byte-identical to the one in
  google/siglip2-base-patch32-256).

The text half uses the `MatMulNBits` and `GatherBlockQuantized` operators from ONNX Runtime's
`com.microsoft` domain. The app runs the files with ONNX Runtime 1.23.2. ONNX Runtime 1.19 cannot
run the text half.

## Licence

The model files are distributed under the Apache License 2.0 (`LICENSE`). See `NOTICE` for
attribution and `MODIFICATIONS.md` for what was changed. The scripts in `build/` are under the
same licence.

## Rebuilding the text half

`build/build.sh` rebuilds `text_model_h32.onnx` from pinned public sources and checks that the
result is byte-identical to the released file. It needs Python 3.9 and the versions in
`build/requirements.txt`, and about 4 GB of free disk space.
