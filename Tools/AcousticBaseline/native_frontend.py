"""Research bindings for 44.1/48kHz PCM conversion and the 16kHz analysis copy."""

import ctypes
import numpy as np

from native_render import load_core


class NativeRateConverter:
    def __init__(self, input_rate, output_rate, channels, library=None):
        self.library = library or load_core()
        self.channels = channels
        self.pointer = ctypes.POINTER(ctypes.c_float)
        self.library.hearlo_rate_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        self.library.hearlo_rate_create.restype = ctypes.c_void_p
        self.library.hearlo_rate_destroy.argtypes = [ctypes.c_void_p]
        self.library.hearlo_rate_destroy.restype = None
        self.library.hearlo_rate_reset.argtypes = [ctypes.c_void_p]
        self.library.hearlo_rate_reset.restype = None
        self.library.hearlo_rate_capacity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.library.hearlo_rate_capacity.restype = ctypes.c_uint64
        self.library.hearlo_rate_process.argtypes = [ctypes.c_void_p, self.pointer, ctypes.c_uint32,
                                                    self.pointer, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        self.library.hearlo_rate_process.restype = ctypes.c_int
        self.context = self.library.hearlo_rate_create(input_rate, output_rate, channels)
        if not self.context:
            raise ValueError("Cannot create native 44.1/48kHz mono/stereo rate converter")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.library.hearlo_rate_destroy(self.context)
        self.context = None

    def reset(self):
        self.library.hearlo_rate_reset(self.context)

    def push(self, samples):
        samples = np.asarray(samples)
        expected = (len(samples),) if self.channels == 1 else (len(samples), self.channels)
        if samples.dtype != np.float32 or samples.shape != expected or not samples.flags.c_contiguous:
            raise ValueError("Expected contiguous float32 input matching the channel count")
        capacity = self.library.hearlo_rate_capacity(self.context, len(samples))
        shape = (capacity,) if self.channels == 1 else (capacity, self.channels)
        output = np.empty(shape, dtype=np.float32)
        written = ctypes.c_uint32()
        if not self.library.hearlo_rate_process(self.context, samples.ctypes.data_as(self.pointer), len(samples),
                                                output.ctypes.data_as(self.pointer), capacity, ctypes.byref(written)):
            raise RuntimeError("Native rate conversion output capacity is insufficient")
        if written.value != capacity:
            raise RuntimeError("Native rate conversion sample count changed unexpectedly")
        return output


class NativeCapture(NativeRateConverter):
    def __init__(self, input_rate, channels, library=None):
        super().__init__(input_rate, 48000, channels, library)


class NativeAnalysis:
    def __init__(self, channels, epoch=1, library=None):
        self.library = library or load_core()
        self.channels = channels
        self.epoch = epoch
        self.pointer = ctypes.POINTER(ctypes.c_float)
        self.library.hearlo_analysis_create.argtypes = [ctypes.c_uint32, ctypes.c_uint64]
        self.library.hearlo_analysis_create.restype = ctypes.c_void_p
        self.library.hearlo_analysis_destroy.argtypes = [ctypes.c_void_p]
        self.library.hearlo_analysis_destroy.restype = None
        self.library.hearlo_analysis_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self.library.hearlo_analysis_reset.restype = None
        self.library.hearlo_analysis_process.argtypes = [ctypes.c_void_p, self.pointer, ctypes.c_uint32,
                                                       self.pointer, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        self.library.hearlo_analysis_process.restype = ctypes.c_int
        self.library.hearlo_analysis_map.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                                                   ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        self.library.hearlo_analysis_map.restype = ctypes.c_int
        self.context = self.library.hearlo_analysis_create(channels, epoch)
        if not self.context:
            raise ValueError("Cannot create native mono/stereo analysis resampler")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.library.hearlo_analysis_destroy(self.context)
        self.context = None

    def reset(self, epoch):
        self.library.hearlo_analysis_reset(self.context, epoch)
        self.epoch = epoch

    def push(self, samples):
        samples = np.asarray(samples)
        expected = (len(samples),) if self.channels == 1 else (len(samples), self.channels)
        if samples.dtype != np.float32 or samples.shape != expected or not samples.flags.c_contiguous:
            raise ValueError("Expected contiguous float32 input matching the channel count")
        output = np.empty((len(samples) + 2) // 3, dtype=np.float32)
        written = ctypes.c_uint32()
        if not self.library.hearlo_analysis_process(self.context, samples.ctypes.data_as(self.pointer), len(samples),
                                                    output.ctypes.data_as(self.pointer), len(output), ctypes.byref(written)):
            raise RuntimeError("Native analysis output capacity is insufficient")
        return output[:written.value]

    def map_interval(self, start, end, epoch=None):
        if not 0 <= start < end <= 2**64 - 1:
            return None
        first, last = ctypes.c_uint64(), ctypes.c_uint64()
        valid = self.library.hearlo_analysis_map(self.context, self.epoch if epoch is None else epoch, start, end,
                                                 ctypes.byref(first), ctypes.byref(last))
        return (first.value, last.value) if valid else None
