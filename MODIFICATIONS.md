# Modifications

As required by section 4(b) of the Apache License 2.0, this file states what was changed.

## `text_model_h32.onnx` (changed)

Source: `onnx/text_model.onnx` from onnx-community/siglip2-base-patch32-256-ONNX, revision
`7efccb86b5b6601bfe9e14326e1c11b40b68d44c` (1,129,469,657 bytes, SHA-256
`e8950ceb970ea302be3559055df99af8a1c5e1bf5a25e34d4ed0069340a3c8aa`). All 198 text weights in
that file were checked to be byte-identical to Google's `model.safetensors` at revision
`94dffa8cb1179de3e03f091dbc3917e5d5a9ae84`.

Changes, made on 25 December 2026:

1. **Text layers** (`build/quant_text_layers.py`): every matrix multiplication was converted
   to 4-bit weights with ONNX Runtime's `MatMul4BitsQuantizer` (blocks of 32, symmetric,
   `MatMulNBits`).
2. **Word table** (`build/quant_word_table.py`): the 256,000 × 768 word table was converted to
   4 bits in blocks of 32 with a zero point per block (`GatherBlockQuantized`). Rows 0–4,095 are
   kept at 8 bits per row instead, because row 0 is the padding token: SigLIP 2 pads every text
   to 64 tokens without a mask, so the error of row 0 counts up to 63 times per search.

The model's structure, inputs, outputs and vocabulary are unchanged. Results differ slightly from
the original: on 1,154 test texts in 14 languages, the mean cosine similarity between this text
half's vectors and the original's is 0.996.

## `vision_model_w8.onnx` (unchanged)

Redistributed as published by wilwil2468/siglip2-base-patch32-256-ONNX-w8, revision
`02ef4fc5ddd9b8c76b4bcb1bb7679cd678dff5cd`. That conversion is itself 8-bit weight-only
quantisation of Google's photo half.

## `tokenizer.json` (unchanged)

Byte-identical to Google's file.
