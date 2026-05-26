# Audio Cache Build Report

Root: `/home/wanghuayang/code/av_seld/data/audio_cache`

Sequences considered: 156
Built: 156
Skipped current: 0
Failed: 0

## Parameters

- `sample_rate`: `24000`
- `fps`: `10`
- `n_fft`: `512`
- `hop_length`: `240`
- `win_length`: `512`
- `n_mels`: `64`
- `gcc_max_lag`: `8`
- `feature_channels`: `22`
- `feature_type`: `logmag_ipd_gccphat`

## Notes

Features are `[T, n_mels, 22]` and contain log magnitude, IPD cosine/sine, and compact GCC-PHAT spatial features aligned to 10 FPS.
