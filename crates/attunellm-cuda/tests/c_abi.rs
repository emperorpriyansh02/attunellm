//! The Rust declarations of the kernels' C functions against the header.
//! Needs neither a GPU nor CUDA: a function missing from the header keeps its
//! C++ name, and only a link of the whole engine would show it.

use std::collections::BTreeSet;

const RUST: &str = include_str!("../src/ffi.rs");
const HEADER: &str = include_str!("../kernels/attunellm.h");

/// Every `atl_…` name followed by a parenthesis, without comments.
fn functions(source: &str) -> BTreeSet<&str> {
    source
        .lines()
        .filter_map(|line| line.split("//").next())
        .flat_map(|code| code.match_indices("atl_").map(move |(at, _)| &code[at..]))
        .filter_map(|rest| {
            let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_')?;
            rest[end..].starts_with('(').then_some(&rest[..end])
        })
        .collect()
}

#[test]
fn every_function_rust_calls_is_in_the_header() {
    let (rust, header) = (functions(RUST), functions(HEADER));
    assert!(rust.len() > 50, "found only {rust:?}");
    let missing: Vec<_> = rust.difference(&header).collect();
    assert!(missing.is_empty(), "not in attunellm.h: {missing:?}");
}
