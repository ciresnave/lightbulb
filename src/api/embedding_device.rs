// SPDX-License-Identifier: MIT OR Apache-2.0
//! The device setting for `/v1/embeddings`. Public through [`super::embedding_models`].

/// Where `/v1/embeddings` runs the encoder (`LIGHTBULB_EMBEDDING_DEVICE`). CPU is the default and always
/// works. An accelerator is NAMED, and one that cannot be used is an error at startup or at load, never a
/// quiet CPU run: asking for the GPU and measuring the CPU is the failure this type exists to prevent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbeddingDevice {
    /// Run on the CPU.
    #[default]
    Cpu,
    /// Run on the CUDA device with this index.
    Cuda(u32),
}

impl EmbeddingDevice {
    /// `""` or `cpu` is the CPU; `cuda` is `cuda:0`; `cuda:<n>` is that card. `vulkan` is recognised and
    /// refused by name (Fuel has the backend, this build does not link it); anything else is an error.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            "vulkan" => Err(
                "vulkan embeddings are not built into this binary (only cpu and cuda[:n])".into(),
            ),
            _ => match s.strip_prefix("cuda:").map(str::parse::<u32>) {
                Some(Ok(n)) => Ok(Self::Cuda(n)),
                _ => Err(format!(
                    "{raw:?} is not a device: use cpu, cuda or cuda:<n>"
                )),
            },
        }
    }

    /// `"cpu"` or `"cuda:<n>"`, the spelling `/v1/models` reports.
    pub fn label(self) -> String {
        match self {
            Self::Cpu => "cpu".into(),
            Self::Cuda(n) => format!("cuda:{n}"),
        }
    }
}
