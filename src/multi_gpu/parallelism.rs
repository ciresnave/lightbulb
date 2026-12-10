// SPDX-License-Identifier: MIT OR Apache-2.0
//! How a model is split across devices.

/// Parallelism strategy for multi-GPU inference
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelismMode {
    /// Single GPU (no parallelism)
    Single,

    /// Tensor parallelism: split weights column/row-wise across GPUs
    TensorParallel {
        /// Number of GPUs (world size)
        world_size: usize,
    },

    /// Pipeline parallelism: split layers across GPUs
    PipelineParallel {
        /// Number of pipeline stages (GPUs)
        num_stages: usize,

        /// Micro-batch size for pipeline scheduling
        micro_batch_size: usize,
    },

    /// Hybrid: tensor parallelism within stages, pipeline between stages
    Hybrid {
        /// Tensor parallel world size per stage
        tensor_world_size: usize,

        /// Number of pipeline stages
        pipeline_stages: usize,

        /// Micro-batch size
        micro_batch_size: usize,
    },
}

impl ParallelismMode {
    /// Total number of GPUs required
    pub fn num_gpus(&self) -> usize {
        match self {
            Self::Single => 1,
            Self::TensorParallel { world_size } => *world_size,
            Self::PipelineParallel { num_stages, .. } => *num_stages,
            Self::Hybrid {
                tensor_world_size,
                pipeline_stages,
                ..
            } => tensor_world_size * pipeline_stages,
        }
    }

    /// Communication pattern description
    pub fn communication_pattern(&self) -> &str {
        match self {
            Self::Single => "None",
            Self::TensorParallel { .. } => "All-reduce per layer (high frequency)",
            Self::PipelineParallel { .. } => "Point-to-point between stages (low frequency)",
            Self::Hybrid { .. } => "All-reduce within stages + P2P between stages",
        }
    }
}
