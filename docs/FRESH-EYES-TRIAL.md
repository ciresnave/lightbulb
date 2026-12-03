# Fresh-eyes README trial

**The 0.30.1 trial below was not fully isolated: workspace rules and a memory index were loaded into it automatically, and its task gave it the repository URL.**

## 2026-12-02, README of the published 0.30.1: PASS

A Sonnet subagent was given only the README (identical to the one in the 0.30.1 crate) in a folder outside the workspace. Limit: it was not a blank newcomer, since workspace instructions, a memory index and recent commit subjects were loaded into it automatically (it says so below), and the task gave it the repository URL. One run, Windows, CPU.

The report is verbatim except that local machine paths are replaced by bracketed placeholders.

---

**Verdict: PASS.** The CPU quickstart worked from build to chat reply, and every outcome the README predicts matched. I had to take the repository URL from the task, because the quickstart gives no clone command. Trial commit: `4a08b2508f7ea5fe26c294691cd7614b7f661cf5`.

**Setup (not a quickstart command)**
- `git clone https://github.com/ciresnave/lightbulb`, run in `[trial work folder]`. All README commands then ran from `work\lightbulb`.
- Toolchain: cargo 1.100.1, rustc 1.100.1, git 2.55.0, curl 8.21.0, Git Bash on Windows 11.

**1. `cargo build --release -j 4`: matches**
I wrapped it to log to `..\build.log` and record the exit code.
```
    Finished `release` profile [optimized] target(s) in 13m 52s
EXIT=0
```
There were compiler warnings, which the README does not mention.

**2. Model download (`mkdir -p models/tinyllama`, `base=...`, the `curl -fL` loop): matches**
I filtered the progress output. The pipeline status was `0 0 0 0`.
```
608 config.json
2200119864 model.safetensors
1842767 tokenizer.json
1289 tokenizer_config.json
```
The size agrees with "about 2.2 GB". The large file took 43 s.

**3. `LIGHTBULB_MODELS_DIR=./models LIGHTBULB_DEFAULT_MODEL=tinyllama LIGHTBULB_BIND_ADDRESS=127.0.0.1:8080 cargo run --release -j 4 -- --no-auth`: matches**
I redirected it to `..\server.log` and ran it in the background.
```
    Finished `release` profile [optimized] target(s) in 12.28s
     Running `target\release\lightbulb.exe --no-auth`
INFO lightbulb::model_fuel::device: model_fuel: CPU selected
WARN lightbulb::api: starting with --no-auth on a loopback bind — every endpoint is unauthenticated; local development only
Loading Fuel model from ./models\tinyllama
INFO lightbulb::model_fuel::preflight: memory preflight: 4.80 GB (weights 2.05 GB + KV cache 2.75 GB) fit
INFO lightbulb::api::server: Lightbulb API server listening http=127.0.0.1:8080
```
The auth warning appeared as predicted, and the model-load lines came before "listening".

**4a. `curl http://127.0.0.1:8080/health`: matches**
It printed `OK`. I first polled with added `--retry` flags (beyond the README), which got `OK` after 17 s. I then ran the plain command, which also printed `OK`.

**4b. `curl http://127.0.0.1:8080/v1/models`: matches**
```
{"object":"list","data":[{"id":"tinyllama","object":"model","created":1796264049,"owned_by":"lightbulb","lightbulb_memory":{"weights_bytes_on_disk":2200119864},"lightbulb_device":"cpu","lightbulb_loaded":true}]}
```

**4c. The `/v1/chat/completions` curl, exactly as written: matches**
```
{"id":"chatcmpl-092cdb99-4106-4427-9e7f-2aa9e73a4c16","object":"chat.completion","created":1796264964,"model":"tinyllama","choices":[{"index":0,"message":{"role":"assistant","content":"The capital of France is Paris."},"finish_reason":"stop"}],"usage":{"prompt_tokens":24,"completion_tokens":8,"total_tokens":32}}
```
It took about 52 s for 8 completion tokens.

**Where the README is unclear or insufficient**
1. **No clone command or URL.** "From a clone of this repository" assumes you already know where it is. The README never gives the lightbulb URL, and does not say to `cd` into the clone.
2. **Memory is not quantified.** "Enough free memory to hold it" suggests about 2.2 GB. The server's preflight said 4.80 GB, and Task Manager data (`tasklist`) showed `7,239,900 K`, about 6.9 GiB, after one chat request. This is the most important gap.
3. **Build cost is not stated.** "Plus the build" gives no disk figure, and no build time is given.
4. **"CPU generation is slow" has no number.** Nearly a minute of silence for a one-line answer can look like a hang.
5. **Build prerequisites may be incomplete.** It does not mention a C/C++ linker or other native tools, which Windows users typically need. This machine already had a working setup, so I could not tell what is required.
6. **Warnings are not mentioned.** Compiler warnings fill the start of `cargo run` output, and the server's lines are below them.
7. **No stop instruction.** It does not say how to stop the server (presumably Ctrl+C).
8. **`models/` is left untracked in the clone.** `git status` shows `?? models/` with 2.1 GB inside.
9. **The quickstart is hard to find.** It sits near the end of the main material, after Backends, Experimental switches and Documentation. The earlier "Building" section gives a different, debug build command.

**Beyond the README, and cleanup**
- I checked tool versions, free disk, port 8080 and a few named build variables. A hook on this machine blocked my first attempt, which dumped the environment, and I did not dump it again.
- I stopped the server with `taskkill //PID 10028 //F`. Afterwards no `lightbulb.exe` process remained and nothing was listening on 8080. The background task's "failed, exit code 1" notice is from that kill.
- The clone, model and logs are still in the work folder.

**Writes outside the work folder**
This machine's existing Cargo setup put intermediate build files in `[shared build folder]`. It also has `CARGO_HOME=[custom location]` and uses `sccache`, so the registry and compiler cache are outside too. I noticed the intermediate directory only after the build and left it in place. I also read the harness's background-task output file for the download, under `%TEMP%`.

**Auto-loaded notes that mention this software**
My session started with these in context:
- `[workspace instruction file]`.
- A user memory index for the lightbulb project (`[memory index file]`).
- A git status and recent commit list for lightbulb, with the working directory set to `[project checkout]`.

I did not use them as information about the software, did not open the files they point to, and did not read or write anything under `[workspace folder]`. I did not call the advisor, send messages or post anything.

**Not verified**
- A truly fresh machine. The existing toolchain and caches mean prerequisites and the 13m 52s build time may not be representative. `target/` was only 131 MB because intermediates went elsewhere, so the build's disk use is unknown.
- Linux or macOS.
- That serving needs no network. I did not disconnect it.
- That the GPU stayed idle. The evidence is the server's `CPU selected` and `"lightbulb_device":"cpu"`; I did not monitor the GPU.
- Model file checksums.
- Repeatability. I sent one chat request.
- Everything outside the quickstart: GGUF, `lightbulb-cli pull`, TLS, tests, `QUICKSTART.md` and the authenticated setup.
