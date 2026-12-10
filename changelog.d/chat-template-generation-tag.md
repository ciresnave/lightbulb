kind: Laguna 2.1 chat support: its template renders, `enable_thinking`, reasoning returned apart from the answer, tool calls parsed; `tojson` and numbers match `transformers`
---
Chat templates that use the `transformers` `{% generation %}` tag, such as those of Laguna XS 2.1 and S 2.1, failed to
parse in minijinja. The tag now renders its body. Checked: both templates render the same text as `transformers` 5.27.0
over three conversations, one with tools (`tests/chat_template_laguna.rs`). No Laguna model was loaded or run.

`tojson` in a chat template now writes what `transformers` writes, for every model: `{"a": 1}` rather than
`{"a":1}`, `<`, `>`, `&` and `'` unescaped, and `ensure_ascii` and `indent` accepted. A template that used `tojson`
(typically for tool definitions) now produces a different prompt.

Numbers in tool definitions and tool-call arguments reached a chat template as a map,
`{"$serde_json::private::Number": "2"}`, because a dependency enables serde_json's `arbitrary_precision`. They now
reach it as numbers (the Laguna test renders integer and float arguments).

`/v1/chat/completions` accepts `chat_template_kwargs` with `enable_thinking` and `preserve_thinking` (booleans), bound
as variables of the checkpoint's chat template; left unset, the template's own default applies. Any other key is now
an error (it was silently ignored). `ChatCompletionRequest` has the new field `chat_template_kwargs`.

For a checkpoint with the Laguna (`poolside_v1`) template, `/v1/chat/completions` returns the model's reasoning as
`reasoning_content`, apart from `content`, streamed and not, and reads its
`<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>` tool calls. History messages may carry
`reasoning_content` (or `reasoning`) for the template to show. `ChatMessage` has the new fields `reasoning_content` and
`reasoning`. Tested against a stub model; no Laguna model was loaded or run.
