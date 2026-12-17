# lightbulb agent notes

Portfolio rules are in `C:\Projects\CLAUDE.md`; this file adds project-only lines.

- nvcc needs `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` (`NVCC_APPEND_FLAGS` works; `tools/build-slot.py` sets it): set it in any build script, CI job or self-hosted runner env that calls nvcc outside a slot (CireSnave board 682 D; without it cudafe++ dies 0xC0000005 on MSVC 14.52 and 14.53). Checked 2026-12-17: no workflow here builds CUDA (`.github/workflows` has no nvcc/CUDA build), so nothing else to set yet.
