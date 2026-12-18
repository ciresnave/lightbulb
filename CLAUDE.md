# lightbulb agent notes

Portfolio rules are in `C:\Projects\CLAUDE.md`; this file adds project-only lines.

## CUDA builds

- nvcc needs `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` (CireSnave board 682 D).
- Set it with `NVCC_APPEND_FLAGS`; `tools/build-slot.py` sets it for every slot command.
- Set it yourself in any build script, CI job or self-hosted runner env that calls nvcc outside a slot.
- Why: without it cudafe++ dies with 0xC0000005 on the Microsoft C++ compiler (MSVC) toolsets 14.52 and 14.53.
- Checked 2026-12-17: no workflow under `.github/workflows` builds CUDA, so nothing else needs it yet.
