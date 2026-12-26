import sys, onnx
from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer, DefaultWeightOnlyQuantConfig
from onnxruntime.quantization import quant_utils
src, dst = sys.argv[1], sys.argv[2]
model = onnx.load(src)
cfg = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=4, quant_format=quant_utils.QuantFormat.QOperator)
q = MatMul4BitsQuantizer(model, algo_config=cfg)
q.process()
q.model.save_model_to_file(dst, use_external_data_format=False)
print('saved')
