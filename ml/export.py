"""Export a Keras model to ONNX, quantise to int8, and report speed before and after.
Example: python -m ml.export models/efficientnet.keras
"""
import sys
from pathlib import Path
import numpy as np
from .evaluate import latency_ms
from .infer import Classifier

def main(path):
    import tensorflow as tf
    import tf2onnx
    from tensorflow import keras
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    from onnxruntime.quantization import quantize_dynamic, QuantType
    src = Path(path)
    onnx_path = src.with_suffix(".onnx")
    model = keras.models.load_model(src)
    shape = (None, *model.inputs[0].shape[1:])
    spec = [tf.TensorSpec(shape, tf.float32, name="input")]
    fn = tf.function(lambda x: model(x, training=False), input_signature=spec)
    # Freeze first, so constants (EfficientNet's normalisation) become part of the graph
    frozen = convert_variables_to_constants_v2(fn.get_concrete_function())
    tf2onnx.convert.from_graph_def(
        frozen.graph.as_graph_def(), input_names=[t.name for t in frozen.inputs],
        output_names=[t.name for t in frozen.outputs], opset=17, output_path=str(onnx_path))
    q_path = src.with_name(src.stem + "_int8.onnx")
    quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QUInt8)
    face = np.random.default_rng(0).integers(0, 255, (96, 96, 3), "uint8")
    for p in (src, onnx_path, q_path):
        ms = latency_ms(Classifier(p), face)
        print(f"{p.name:32} {p.stat().st_size/1e6:7.1f} MB  {ms:7.1f} ms  {1000/ms:6.1f} faces/s")
    print("Now run ml.evaluate on all three: quantisation can lower accuracy.")

if __name__ == "__main__":
    main(sys.argv[1])
