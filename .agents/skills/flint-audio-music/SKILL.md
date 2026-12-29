---
name: flint-audio-music
description: Synthesize procedural soundscapes, live pattern music, QOA 5:1 audio assets, BVH8 raycast room acoustics, Woodworth HRTF spatialization, and local Kokoro/Magenta-RT neural audio in Pure-Mojo 1.3. Use for game audio, sound effects, interactive music, TTS, or spatial acoustics.
---

# Flint Procedural Audio, Spatial Acoustics & Music (`flint-audio-music`)

Deliver zero-dependency game audio, spatial acoustics, and generative soundscapes in 100% Pure-Mojo 1.3 (native OS PulseAudio/ALSA + browser WebAudio procedural graphs).

## Workflow
1. **Core Engine Audio & Spatial Acoustics (`src/flint/audio/`):**
   - Pure-Mojo QOA 5:1 codec, BVH8 raycast acoustics & Sabine RT60 reverb estimation, multithreaded `AudioServer` with Woodworth HRTF panning and BS.1770 LUFS true-peak limiter.
   - Verify quickly with `bash tools/flint.sh lab audio_ui --fast`.
2. **Live Pattern Synth (`src/flint/cycles/`):**
   - Deterministic rhythmic pattern synthesis and procedural Foley layers.
3. **Local Neural Speech & Music (`src/flint/ml/{kokoro,magenta_rt,audio_codec_gpu}.mojo`):**
   - Local ONNX/MAX GPU speech synthesis (`kokoro`) and real-time music generation (`magenta_rt`).
4. **Browser Procedural WebAudio:**
   - Synthesize zero-asset nature/UI soundscapes via WebAudio noise buffers, biquad wind filters, and FM chime oscillators (see `examples/flint_pascal_editor/app.js`) unlocked cleanly on user gesture.

## Quality Gate
- Zero external audio wrapper libraries (no miniaudio/FMOD/OpenAL).
- Always obey BS.1770 LUFS headroom and browser AudioContext gesture-unlock rules.
