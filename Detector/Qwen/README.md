# Native Qwen trial

Build23 offers the guarded dual-head candidate alongside the existing Chinese
lightweight detector. It does not run transcription or a text decoder. Both modes
retain the 100 ms source buffer, existing source mapping and original-audio recovery.
The processing-profile index is `config/processing-profiles.json`.

- One shared Qwen3-ASR-0.6B audio tower + projector, 186,376,192 parameters,
  F32 GGML Metal; no second encoder pass.
- Two CPU action heads in one ONNX graph (286,096 deployed parameters).
  Original entry NPZ SHA256:
  `44f7285c45ca82b866495d72d60f502f29abaf3e3fa3e67e5d6471f8b0d251df`.
  Continuation NPZ SHA256:
  `c094dc628e244f7033354c7b36776671da99fa46382699c836ce25df1c390b4e`.
  ONNX SHA256:
  `55cd44aa75a358c002bfe4c4fb437dd77c878014c638a1bf82c723900e4df348`.
  The new head cannot initiate attenuation. It may sustain an already adjacent
  interval. Standalone replacement failed because of 60 ms added known-normal
  contact; a different source origin still grows an unknown tail by 60 ms.
  Both failures remain recorded. Latest audition found acceptable transitions
  and no noticed normal-word harm, but perceived filler residue was unchanged.
- PlaybackFeed prepares real normalized PCM and notifies analysis before rendering.
  PlaybackWorker renders at the midpoint of the existing callback period on
  analysis routes. At 20 ms callbacks, source delay + output queue remains 120 ms;
  no larger ring or source buffer is introduced. This is not physical latency.
- Mute uses zero gain with 3 ms smoothstep edges inside accepted intervals.
  Gentle/strong retain their existing gain and curves; Qwen strong uses the
  previously auditioned decibel curve. Timing fields are included in diagnostics.
- Fixed acceptance point `0.005040474721221557`. Entry requires three 20 ms cells;
  an adjacent accepted sound may continue when either head passes its first two cells.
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
Build23 uses `build/models/qwen-guarded-continuity-b23`. Its weights are identical
to the guarded-continuity audition; only provenance metadata is clarified for
release. Build22's single-head export remains archived at
`build/models/qwen-onset-adapted-b22`. Current runtime expects a four-logit output
per cell and rejects a single-head artifact. Timely touching mute intervals merge
without expanding their union; late joins and real gaps retain bounded fades.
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
