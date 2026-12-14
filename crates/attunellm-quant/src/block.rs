//! Byte-exact GGUF block layouts.
//!
//! Each struct matches llama.cpp's `ggml-common.h` field for field.
//! `#[repr(C)]` fixes the field order; `Pod` lets `bytemuck` read a block
//! straight from bytes. Scales are stored little-endian.

use bytemuck::{Pod, Zeroable};

/// 32 int8 values sharing one f16 scale `d`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; 32],
}

/// 32 4-bit values (two per byte) sharing one f16 scale `d`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; 16],
}

/// 32 FP4 E2M1 values (two per byte) sharing one E8M0 scale `e`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BlockMxfp4 {
    pub e: u8,
    pub qs: [u8; 16],
}

/// 64 FP4 E2M1 values in four sub-blocks of 16, one E4M3 scale each.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BlockNvfp4 {
    pub d: [u8; 4],
    pub qs: [u8; 32],
}

// If a layout is wrong, the build fails here instead of a decode going wrong later.
const _: () = assert!(size_of::<BlockQ8_0>() == 34);
const _: () = assert!(size_of::<BlockQ4_0>() == 18);
const _: () = assert!(size_of::<BlockMxfp4>() == 17);
const _: () = assert!(size_of::<BlockNvfp4>() == 36);
