# H32 word table: 4-bit blocks of 32 with a zero point per block (GatherBlockQuantized), plus the
# first KEEP rows at 8 bits per row with standard operators. Row 0 is the padding token: SigLIP 2
# pads every search to 64 tokens without a mask, so its error counts up to 63 times per search.
#   python quant_word_table.py SRC_4BIT_TEXT_WITH_FP32_TABLE DST [KEEP=4096] [--emulate]
# --emulate writes a Mac test copy that uses a plain Gather of the decoded 4-bit table instead of
# GatherBlockQuantized (same numbers, runs on older ONNX Runtime versions).
import sys, onnx, numpy as np
from onnx import numpy_helper, helper, TensorProto
args = [a for a in sys.argv[1:] if not a.startswith('--')]
src, dst = args[0], args[1]
KEEP = int(args[2]) if len(args) > 2 else 4096
EMULATE = '--emulate' in sys.argv
BLOCK = 32
m = onnx.load(src); g = m.graph
emb = [i for i in g.initializer if len(i.dims) == 2 and i.dims[0] > 100000][0]
w = numpy_helper.to_array(emb).astype(np.float32)
rows, cols = w.shape; nb = cols // BLOCK
blocks = w.reshape(rows, nb, BLOCK)
lo = np.minimum(blocks.min(axis=2), 0); hi = np.maximum(blocks.max(axis=2), 0)
scale = (hi - lo) / 15.0; scale[scale == 0] = 1.0
zp = np.clip(np.round(-lo / scale), 0, 15).astype(np.uint8)
q = np.clip(np.round(blocks / scale[:, :, None]) + zp[:, :, None], 0, 15).astype(np.uint8)
q2 = q.reshape(rows, cols)
packed = (q2[:, 0::2] | (q2[:, 1::2] << 4)).astype(np.uint8)
zpp = (zp[:, 0::2] | (zp[:, 1::2] << 4)).astype(np.uint8)
s8 = np.abs(w[:KEEP]).max(axis=1, keepdims=True) / 127.0; s8[s8 == 0] = 1.0
q8 = np.clip(np.round(w[:KEEP] / s8), -127, 127).astype(np.int8)

gnode = [n for n in g.node if n.op_type == 'Gather' and n.input[0] == emb.name][0]
ids, out = gnode.input[1], gnode.output[0]
g.initializer.remove(emb)
nodes = []
if EMULATE:
    deq = ((q.astype(np.float32) - zp[:, :, None]) * scale[:, :, None]).reshape(rows, cols)
    g.initializer.append(numpy_helper.from_array(deq, 'emb_q4_decoded'))
    nodes.append(helper.make_node('Gather', ['emb_q4_decoded', ids], ['emb_q4_rows'], axis=0))
else:
    g.initializer.extend([numpy_helper.from_array(packed, 'emb_q4'), numpy_helper.from_array(scale.astype(np.float32), 'emb_scale'),
                          numpy_helper.from_array(zpp, 'emb_zp')])
    nodes.append(helper.make_node('GatherBlockQuantized', ['emb_q4', ids, 'emb_scale', 'emb_zp'], ['emb_q4_rows'],
                                  domain='com.microsoft', gather_axis=0, quantize_axis=1, block_size=BLOCK, bits=4))
g.initializer.extend([numpy_helper.from_array(q8, 'emb_q8'), numpy_helper.from_array(s8.astype(np.float32), 'emb_s8'),
                      numpy_helper.from_array(np.array(KEEP - 1, dtype=np.int64), 'emb_keep_last'),
                      numpy_helper.from_array(np.array(KEEP, dtype=np.int64), 'emb_keep'),
                      numpy_helper.from_array(np.array([-1], dtype=np.int64), 'emb_last_axis')])
nodes += [
    helper.make_node('Min', [ids, 'emb_keep_last'], ['emb_small_ids']),
    helper.make_node('Gather', ['emb_q8', 'emb_small_ids'], ['emb_q8_rows'], axis=0),
    helper.make_node('Cast', ['emb_q8_rows'], ['emb_q8_float'], to=TensorProto.FLOAT),
    helper.make_node('Gather', ['emb_s8', 'emb_small_ids'], ['emb_s8_rows'], axis=0),
    helper.make_node('Mul', ['emb_q8_float', 'emb_s8_rows'], ['emb_q8_decoded']),
    helper.make_node('Less', [ids, 'emb_keep'], ['emb_is_small']),
    helper.make_node('Unsqueeze', ['emb_is_small', 'emb_last_axis'], ['emb_is_small_3d']),
    helper.make_node('Where', ['emb_is_small_3d', 'emb_q8_decoded', 'emb_q4_rows'], [out]),
]
idx = list(g.node).index(gnode); g.node.remove(gnode)
for k, n in enumerate(nodes): g.node.insert(idx + k, n)
if not EMULATE and not any(o.domain == 'com.microsoft' for o in m.opset_import):
    m.opset_import.append(helper.make_opsetid('com.microsoft', 1))
onnx.checker.check_model(m) if EMULATE else None
onnx.save(m, dst)
print('saved', dst, 'keep', KEEP, 'opset', [(o.domain, o.version) for o in m.opset_import])
