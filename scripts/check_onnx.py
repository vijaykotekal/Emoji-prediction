import onnx
import onnxruntime as ort
import os

m = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'artifacts', 'model.onnx'))
print('Loading',m)
model=onnx.load(m)
onnx.checker.check_model(model)
print('ONNX model is valid')
sess=ort.InferenceSession(m)
print('ONNXRuntime session created, inputs:',[i.name for i in sess.get_inputs()])
