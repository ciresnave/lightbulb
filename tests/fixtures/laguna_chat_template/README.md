# Laguna chat template fixtures

`xs-2.1.chat_template.jinja` and `s-2.1.chat_template.jinja` are the `chat_template.jinja` files of
[`poolside/Laguna-XS-2.1`](https://huggingface.co/poolside/Laguna-XS-2.1) and
[`poolside/Laguna-S-2.1`](https://huggingface.co/poolside/Laguna-S-2.1), downloaded with
`hf download <repo> chat_template.jinja LICENSE.md` on 2026-12-09, **unmodified**:

| file | bytes | sha256 |
|---|---|---|
| `xs-2.1.chat_template.jinja` | 3874 | `2d3c724b3c2e9eb71fe9ccc5423ff268a370a8bfa89e9238b6de14fe000825c8` |
| `s-2.1.chat_template.jinja` | 3961 | `444819b8ad4612870827ac05b9147fe9e3344d3850cae8c2790898fc514099ff` |

Licence: OpenMDW-1.1; `LICENSE.md` here is the copy both repositories carry. Copyright belongs to
Poolside; this crate claims none of it. The files are carried only to test our renderer, and are not
compiled into any binary.

`expected.json` holds each case's input and the rendering of both templates by `transformers` 5.27.0
(`transformers.utils.chat_template_utils.render_jinja_template`, `jinja2` 3.1.6,
`add_generation_prompt=True`). Object keys are sorted before rendering, because Lightbulb's JSON maps
are key-sorted; a client's own key order is not preserved. `.gitattributes` pins this directory to LF.

`expected_kwargs.json` holds one conversation, with reasoning on its assistant turn, and the rendering of
both templates by the same `transformers` for four `chat_template_kwargs` settings.
