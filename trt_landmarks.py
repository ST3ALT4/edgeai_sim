# ─────────────────────────────────────────
#  trt_landmarks.py  —  The hand landmark model on the GPU (TensorRT)
#
#  nvinfer can only crop straight rectangles, but this model needs each hand
#  rotated upright, so it runs through TensorRT's Python API instead. CUDA
#  memory is handled with ctypes to avoid another dependency.
# ─────────────────────────────────────────

import ctypes
import os

import numpy as np
import tensorrt as trt

from hand_models import HAND_INPUT, LandmarkModel
from model_files import HAND_MODEL, ensure

_HOST_TO_DEVICE, _DEVICE_TO_HOST = 1, 2


def _load_cuda():
    # By name, so LD_LIBRARY_PATH applies: the Nano mounts its own CUDA into the
    # container at start-up, where ldconfig's prebuilt index cannot see it.
    return ctypes.CDLL("libcudart.so")


class TensorRTLandmarkModel(LandmarkModel):
    def __init__(self):
        self._cuda = _load_cuda()
        self._check(self._cuda.cudaSetDevice(0))
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._engine = self._load_engine()
        self._context = self._engine.create_execution_context()

        # One GPU buffer and one CPU array per model input/output.
        self._device, self._host, self._index = [], [], {}
        for i in range(self._engine.num_bindings):
            array = np.zeros(tuple(self._engine.get_binding_shape(i)), dtype=np.float32)
            pointer = ctypes.c_void_p()
            self._check(self._cuda.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(array.nbytes)))
            self._device.append(pointer)
            self._host.append(array)
            self._index[self._engine.get_binding_name(i)] = i
        self._input = next(i for i in range(len(self._host)) if self._engine.binding_is_input(i))
        assert self._host[self._input].shape == (1, HAND_INPUT, HAND_INPUT, 3)

    def forward(self, blob):
        # GStreamer calls this from its own thread, which must select the GPU.
        self._check(self._cuda.cudaSetDevice(0))
        blob = np.ascontiguousarray(blob, dtype=np.float32)
        self._copy(self._device[self._input], blob.ctypes.data_as(ctypes.c_void_p),
                   blob.nbytes, _HOST_TO_DEVICE)
        if not self._context.execute_v2([pointer.value for pointer in self._device]):
            raise RuntimeError("TensorRT inference failed")
        return self._read("Identity"), float(self._read("Identity_1").ravel()[0])

    def _read(self, name):
        i = self._index[name]
        array = self._host[i]
        self._copy(array.ctypes.data_as(ctypes.c_void_p), self._device[i],
                   array.nbytes, _DEVICE_TO_HOST)
        return array

    def _copy(self, target, source, size, direction):
        self._check(self._cuda.cudaMemcpy(target, source, ctypes.c_size_t(size), direction))

    @staticmethod
    def _check(status):
        if status != 0:
            raise RuntimeError("CUDA error {}".format(status))

    def _load_engine(self):
        """Load the cached engine, or build it (minutes on a Nano) and cache it."""
        runtime = trt.Runtime(self._logger)
        cache = "{}_trt{}_fp16.engine".format(HAND_MODEL, trt.__version__)
        if os.path.exists(cache):
            with open(cache, "rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            if engine is not None:
                return engine
            print("[WARN] Cached landmark engine does not fit this GPU; rebuilding.")

        print("[INFO] Building the landmark TensorRT engine (first run only) ...")
        builder = trt.Builder(self._logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, self._logger)
        with open(ensure(HAND_MODEL), "rb") as f:
            if not parser.parse(f.read()):
                raise RuntimeError("TensorRT cannot parse the model: {}".format(parser.get_error(0)))
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        engine = builder.build_engine(network, config)
        if engine is None:
            raise RuntimeError("TensorRT could not build the landmark engine")
        with open(cache + ".part", "wb") as f:
            f.write(bytearray(engine.serialize()))
        os.replace(cache + ".part", cache)
        return engine
