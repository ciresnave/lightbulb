kind: logit_bias is applied
---
`logit_bias` on `/v1/chat/completions` and `/v1/completions` now changes the sampling instead of being refused. The request's map of token id (a string) to a bias in `[-100, 100]` is passed to Fuel 0.101, which adds it to the logits before temperature and the top-k, top-p and min-p filters; the reported logprobs stay those of the unbiased distribution. A bad key, a value outside the range or a map of the wrong shape is a 400 with the reason, and so is a token id outside the tokenizer's vocabulary on a non-streaming request (a stream reports it as an error event, because its headers are already sent). `null` and `{}` change nothing.

Verified on the tiny test model: +100 on a token greedy would not pick makes every step choose it, -100 removes the token greedy picks, and an id past the vocabulary is rejected at admission. No real checkpoint has been run with a bias.

Fuel is pinned to 0.101.1 (from 0.101.0); the lockfile and the third-party licence list are refreshed to match.
