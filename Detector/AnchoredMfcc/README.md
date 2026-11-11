# Anchored MFCC Chinese trial detector

`MfccFrontend.hpp` supplies the streaming input for `MfaLinearDetector`.
The `mfa-linear` build profile is wired into the installed Chinese trial:
16kHz PCM → MFCC → one ONNX graph → source intervals → existing playback gain.
Processing remains off until the user enables it. The runtime uses no ASR,
GMM inference, Python or cloud service.

It uses the existing Apache-2.0 kaldi-native-fbank 1.22.3 `OnlineMfcc` dependency.
Input is contiguous 16kHz mono float PCM, in blocks of 1–320 samples; the product
packet path supplies complete 320-sample blocks. The original MFA configuration
is used: 25ms Povey windows, 10ms hop, 23 Mel bins from 20–7800Hz, 13 coefficients,
no energy replacement, no dithering, preemphasis 0.97, and lifter 22.
PCM is rounded to nearest even after multiplying by 32768, without int16 clipping.
The worker thread must retain its standard `FE_TONEAREST` rounding mode.

There is no EOF flush. Consumed feature rows are popped. A discontinuity, epoch,
or generation change resets the frontend and sets `MfccBatch.reset`; callers
must then reset context, prefix statistics and neural hidden state together.
An explicit `reset()` likewise requires resetting those caller-owned states.
Frame `k` represents the half-open analysis-domain cell `[160*k,160*(k+1))`
relative to the supplied origin. `AnalysisFeed` owns the later FIR group-delay
compensation and the conversion back to the shared 48kHz playback timeline.

`MfaLinearDetector` retains seven MFCC rows, the available-prefix mean and a
32-element recurrent state. The ONNX inputs are `window` (float32, 1×7×13),
`mean` (float64, 1×13) and `hidden` (float32, 1×1×32); outputs are six logits
and `next_hidden`. The graph contains the fixed LDA projection, raw center MFCC
and trained GRU action head. Only the action logits drive this trial's intervals.
Six consecutive 10ms decisions must reach the fixed acceptance point
0.9872376885394987. Gentle and strong use the same intervals, with the existing
−9dB and −18dB gains respectively. Configuration changes reset all retained state.

The frontend source/numerical checks are recorded in
`build/research/mfa-lda-streaming-mfcc-v1`; native model parity, two-strength XPC
checks and the signed trial are in `build/research/mvp-first-trial-v1`.
The paced full playback and installation checks are in
`build/research/mvp-first-trial-playback-v1`. These establish the tested software
path, not physical latency or independent model quality. Normal words including
“然后” can be attenuated and short fillers can be missed; the trial has not
passed the original full MVP acceptance criteria.
