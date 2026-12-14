//! Koharu's models run over a project's pages: every stage on every page in
//! one click, or one stage by hand on a page, a block, or a painted area. The
//! README is the design.

mod config;
mod error;
mod event;
mod gpu;
mod pipeline;
mod request;
mod scheduler;
mod stages;

pub use config::PipelineConfig;
pub use error::{Error, Result};
pub use event::{Event, Outcome, ResourceSample, RunId, TokenUsage};
pub use gpu::LoadedModel;
pub use pipeline::Pipeline;
pub use request::{Area, Request, Stage, Target};
pub use stages::{
    detect::{Detector, DetectorConfig, Thresholds},
    inpaint::{DEFAULT_INPAINT_PROMPT, Inpainter, InpainterConfig},
    recognize::{Recognizer, RecognizerConfig},
    translate::{
        Batching, DEFAULT_BATCH_SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT, TranslatorConfig,
    },
};
