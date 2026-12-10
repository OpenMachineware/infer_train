// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// Attention implementations for different architectures

mod mla;
mod standard;

pub use mla::forward_mla;
pub use standard::forward_standard;
