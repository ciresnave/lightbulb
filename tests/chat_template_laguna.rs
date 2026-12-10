// SPDX-License-Identifier: MIT OR Apache-2.0
//! The real Laguna XS 2.1 and S 2.1 chat templates render through `ChatTemplate` exactly as
//! `transformers` renders them (ROADMAP I2, I3). Both wrap assistant turns in `{% generation %}`.
//! See `tests/fixtures/laguna_chat_template/README.md` for origin, licence and the answer key.

use lightbulb::api::chat_template::{ChatTemplate, Resolution, TemplateKwargs};
use serde_json::Value;

const XS: &str = include_str!("fixtures/laguna_chat_template/xs-2.1.chat_template.jinja");
const S: &str = include_str!("fixtures/laguna_chat_template/s-2.1.chat_template.jinja");
const EXPECTED: &str = include_str!("fixtures/laguna_chat_template/expected.json");
const EXPECTED_KWARGS: &str = include_str!("fixtures/laguna_chat_template/expected_kwargs.json");

fn check(model: &str, source: &str) {
    let template = ChatTemplate {
        source: source.to_string(),
        resolved_by: Resolution::TokenizerConfig,
    };
    let cases: Value = serde_json::from_str(EXPECTED).unwrap();
    let cases = cases.as_object().unwrap();
    assert_eq!(cases.len(), 3);
    for (name, case) in cases {
        let messages = case["messages"].as_array().unwrap();
        let tools = case.get("tools").map(|t| t.as_array().unwrap().as_slice());
        let got = template
            .render_json_with_tools(messages, tools, "<bos>", "<eos>")
            .unwrap_or_else(|e| panic!("{model}/{name}: {e:#}"));
        assert_eq!(got, case[model].as_str().unwrap(), "{model}/{name}");
    }
}

#[test]
fn laguna_xs_matches_transformers() {
    check("xs", XS);
}

#[test]
fn laguna_s_matches_transformers() {
    check("s", S);
}

/// Each `chat_template_kwargs` variant renders as `transformers` renders it, unset ones included.
#[test]
fn laguna_template_kwargs_match_transformers() {
    let expected: Value = serde_json::from_str(EXPECTED_KWARGS).unwrap();
    let messages = expected["messages"].as_array().unwrap();
    let variants = expected["variants"].as_object().unwrap();
    assert_eq!(variants.len(), 4);
    for (model, source) in [("xs", XS), ("s", S)] {
        let template = ChatTemplate {
            source: source.to_string(),
            resolved_by: Resolution::TokenizerConfig,
        };
        for (name, case) in variants {
            let kwargs: TemplateKwargs =
                serde_json::from_value(case["chat_template_kwargs"].clone()).unwrap();
            let got = template
                .render_json_with_kwargs(messages, None, "<bos>", "<eos>", kwargs)
                .unwrap_or_else(|e| panic!("{model}/{name}: {e:#}"));
            assert_eq!(got, case[model].as_str().unwrap(), "{model}/{name}");
        }
    }
}
