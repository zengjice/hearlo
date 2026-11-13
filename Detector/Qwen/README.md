# Native Qwen trial

Build22 offers this adapted experimental candidate alongside the existing Chinese
lightweight detector. It does not run transcription or a text decoder. Both modes
use the existing 100 ms source buffer, source mapping, gain envelopes, and
original-audio recovery. Build18 Qwen strong uses the auditioned decibel-domain
smoothstep; Qwen gentle and the lightweight model retain amplitude-domain fading.
The selected curve, attack and release travel with each decision and are recorded
in the diagnostic timeline. The mute preset keeps model gain configuration
identical to strong and uses zero playback gain with 3 ms amplitude edges inside
accepted intervals. It preserves source duration. Selecting a model does not enable processing.

- Qwen3-ASR-0.6B audio tower + projector, 186,376,192 parameters, F32 GGML Metal.
- A locally adapted causal action head from
  `qwen-b20-onset-adaptation-v1/model.npz`, SHA256
  `44f7285c45ca82b866495d72d60f502f29abaf3e3fa3e67e5d6471f8b0d251df`.
  A single 143,048-parameter action head runs in ONNX Runtime CPU. Old and new
  human labels supervise actual product prefixes. Original-head soft targets
  constrain only unlabeled Train positions during fitting; the original head
  is absent at runtime, allowing recovery of previously missed targets.
  The threshold is unchanged. Known Dev KEEP prediction is 0 ms with the old
  20/24 targets retained; these exposed-set results are not general accuracy.
  This head adds three confirmed B20 targets to the earlier joint training.
  Listening found fewer residuals without noticed normal-word harm, but the
  original unknown-boundary growth gate failed and remains recorded. Remaining
  misses and short recovery artifacts are disclosed for this MVP trial.
- Fixed acceptance point `0.005040474721221557`. Entry requires three 20 ms cells;
  an adjacent accepted sound may continue when its first two cells still pass.
  A gap or stream reset requires strict entry again. Only the first two cells
  are submitted for attenuation. AnalysisFeed applies its
  FIR source-offset correction once. Gentle/strong use the existing −9/−18 dB.
- Prefixes are limited to the observed part of each two-second block. Up to two
  completed past blocks supply causal head history. No future audio is read.
- Native CPU frontend uses the original Hann window and mel filters, centered
  reflected STFT, log/max normalization and minimum-length/mel padding. A
  precomputed Fourier matrix runs through Accelerate; it does not use Python.
- Only one detector is selected. Switching revokes old gain commands and creates
  a fresh XPC connection/revision. Audio remains dry until loading and warmup
  finish. Metal is required for Qwen; there is no hidden CPU encoder fallback.
- Model load (including Metal shader preparation) has a separate 90 s deadline;
  live requests retain the existing 100 ms failure deadline. The latter is a
  fault bound, not a claim that 100 ms inference meets the latency target.

`Tools/QwenTrial/prepare.py` prepares the original local baseline.
`Tools/QwenTrial/export_adapted.py --composition single` exports one adapted
head, retaining the existing encoder/frontend. The default `minimum` mode
preserves the Build16 exporter. Builds 17 and 18 use
`build/models/qwen-single-head-b17`; Build18 does not retrain the head.
Build22 uses `build/models/qwen-onset-adapted-b22`, the separately verified
single-head export. Timely touching mute intervals now merge without expanding
their union; late joins and real gaps retain bounded separate fades.
No meeting audio goes into the app.
`Tools/QwenTrial/verify.py` preserves the Build9 frontend/clock/decision port
regression. Build21's confirmation parity and signal validation are in
`build/reports/continuous-mute-build21-v1/`; these are not a fresh independent
quality evaluation. The live product consumes immutable causal AnalysisFeed
PCM; the older offline upsampler's last-16-sample prefix replacement is not a
product input transformation.

Dependencies must be explicitly prepared. Configure `HEARLO_QWEN_MODEL_DIR`,
`HEARLO_GGML_ROOT` (llama.cpp root), and `HEARLO_GGML_LIBRARY_DIR` with Metal
libraries that embed their kernels. No configure/build/runtime downloads.
The app contains the two GGML libraries, encoder weights, frontend coefficients,
ONNX head, source metadata and license notices. A target Mac needs no Python,
API credentials or repository paths.

Model provenance: https://huggingface.co/Qwen/Qwen3-ASR-0.6B (Apache-2.0).
GGML: https://github.com/ggml-org/llama.cpp (MIT).

Known limits: previous 20/24 quality figures omit actual compute delays;
small native-port parity tests do not establish overall quality. Late decisions
can miss fillers in the fixed buffer. End-to-end physical latency and real
meeting benefit remain trial measurements; no acceptance gate is declared passed.
