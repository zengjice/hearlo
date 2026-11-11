"""Research binding for the native 16kHz causal log-Mel extractor."""

import ctypes
import numpy as np

from features import BINS
from native_render import load_core


class NativeFeatures:
    def __init__(self, library=None):
        self.library = library or load_core()
        self.pointer = ctypes.POINTER(ctypes.c_float)
        self.library.hearlo_features_create.argtypes = []
        self.library.hearlo_features_create.restype = ctypes.c_void_p
        self.library.hearlo_features_destroy.argtypes = [ctypes.c_void_p]
        self.library.hearlo_features_destroy.restype = None
        self.library.hearlo_features_reset.argtypes = [ctypes.c_void_p]
        self.library.hearlo_features_reset.restype = None
        self.library.hearlo_features_capacity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.library.hearlo_features_capacity.restype = ctypes.c_uint32
        self.library.hearlo_features_process.argtypes = [ctypes.c_void_p, self.pointer, ctypes.c_uint32,
                                                        self.pointer, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        self.library.hearlo_features_process.restype = ctypes.c_int
        self.context = self.library.hearlo_features_create()
        if not self.context:
            raise RuntimeError("Cannot create native log-Mel extractor")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.library.hearlo_features_destroy(self.context)
        self.context = None

    def reset(self):
        self.library.hearlo_features_reset(self.context)

    def push(self, samples):
        samples = np.asarray(samples)
        if samples.ndim != 1 or samples.dtype != np.float32 or not samples.flags.c_contiguous:
            raise ValueError("Expected contiguous mono float32 input at 16kHz")
        if len(samples) > 2**32 - 1:
            raise ValueError("Input exceeds the native sample count limit")
        capacity = self.library.hearlo_features_capacity(self.context, len(samples))
        output = np.empty((capacity, BINS), dtype=np.float32)
        written = ctypes.c_uint32()
        if not self.library.hearlo_features_process(self.context, samples.ctypes.data_as(self.pointer), len(samples),
                                                    output.ctypes.data_as(self.pointer), capacity, ctypes.byref(written)):
            raise RuntimeError("Native log-Mel output capacity is insufficient")
        if written.value != capacity:
            raise RuntimeError("Native log-Mel row count changed unexpectedly")
        return output
