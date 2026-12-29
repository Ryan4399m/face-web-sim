# WavLM base+ (ONNX) -> the first 7 layers with 8-bit matrix weights: 378 MB -> 86 MB, same accuracy here (decision log 47).
# Needs onnx and onnxruntime. python3 voice-model.py <in.onnx> <out.onnx>. Normally run by tools/voice-model.mjs.
import os, sys, tempfile, onnx
from onnx.utils import Extractor
from onnxruntime.quantization import QuantType, quantize_dynamic
src, dst = sys.argv[1:3]
LAYER = '/encoder/layers.6/final_layer_norm/Add_1_output_0'
g = onnx.load(src)
g.graph.value_info.append(onnx.helper.make_tensor_value_info(LAYER, 1, None))
m = Extractor(g).extract_model(['input_values'], [LAYER])
for n in m.graph.node:
    for i, o in enumerate(n.output):
        if o == LAYER: n.output[i] = 'h'
m.graph.output[0].name = 'h'
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, 'float.onnx'); onnx.save(m, f)
    quantize_dynamic(f, dst + '.part', weight_type=QuantType.QUInt8, op_types_to_quantize=['MatMul', 'Gemm'])
os.replace(dst + '.part', dst)
