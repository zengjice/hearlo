# Raw10 experimental worker

This standalone C++ component runs the validated 80-bin single-frame acoustic action/boundary model. It defaults to disabled and does not start audio devices, threads, IPC or playback. The existing five-class product detector is unchanged.

The caller feeds contiguous 16kHz Float32 mono PCM, at most320samples per call. Changing epoch, generation or source position resets the frontend, normalized cache, GRU hidden state and event policy. Four feature frames warm the model before source cell0; feature frame`f` belongs to source cell`f-4`. There is no EOF flush.

`Raw10DecisionPolicy` returns source intervals only after60ms of continuous accepted action/event evidence. Its event state preserves the original30ms confirmation rule. The caller must clip a span with`clipToCallback` at submission using the actual next playback callback in the same16kHz source coordinates. Expired samples remain original. Playback still owns equal-length attenuation and ramps.

Build explicitly with installed dependencies; configuration never downloads:

```sh
cmake -S Detector/Raw10 -B build/raw10-native \
  -DCMAKE_BUILD_TYPE=Release \
  -DHEARLO_ONNXRUNTIME_ROOT="$PWD/build/deps/onnxruntime-1.31.0" \
  -DHEARLO_KNF_ROOT="$PWD/build/research/paraformer-streaming-v1/deps/kaldi_native_fbank" \
  -DHEARLO_RAW10_MODEL="$PWD/build/research/raw10-stateful-native-v1/Raw10Frame.onnx"
cmake --build build/raw10-native --parallel 2
ctest --test-dir build/raw10-native --output-on-failure
```

The constructor validates all three input/output names, Float32 types and fixed dimensions. The expected graph has`features[1,1,80]`,`cache[1,4,80]`,`hidden[1,1,32]` and returns`logits[1,1,6]`,`next_cache`,`next_hidden`. The output pairs mean action, onset and ending; they are not the old five acoustic classes. The operating point is fixed at0.995 with−18dB candidate spans.

ONNX Runtime notices remain in its dependency root. The installed kaldi-native-fbank license is at`build/research/paraformer-streaming-v1/deps/kaldi_native_fbank-1.22.3.dist-info/licenses/LICENSE`; packaging that library and its notices is still required before distribution.

Offline validation is recorded in[the experiment report](../../build/research/raw10-cpp-worker-v1/RESULTS.md). The full product uses20ms XPC packets and a separate source-to-playback mapping; those need validation before this candidate can be enabled. Independent quality, physical added latency and full MVP acceptance remain outstanding.
