//! The nvcc flags `build.rs` makes from `ATTUNELLM_CUDA_ARCH`: checked here,
//! without CUDA, because the build script itself has no tests.

include!("../build_arch.rs");

fn flags(spec: &str) -> Vec<String> {
    nvcc_arch_flags(spec).unwrap()
}

#[test]
fn native_and_one_gpu_build_for_that_gpu_alone() {
    assert_eq!(flags("native"), ["-arch=native"]);
    assert_eq!(flags(" sm_89 "), ["-arch=sm_89"]);
    assert_eq!(flags("sm_120"), ["-arch=sm_120"]);
}

#[test]
fn a_list_builds_each_gpu_and_ptx_for_newer_ones() {
    assert_eq!(
        flags("sm_89,sm_75, sm_120"),
        [
            "-gencode=arch=compute_75,code=sm_75",
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_120,code=sm_120",
            "-gencode=arch=compute_120,code=compute_120",
        ]
    );
    // Repeats count once.
    assert_eq!(flags("sm_75,sm_75").len(), 2);
}

#[test]
fn all_covers_turing_to_blackwell() {
    let all = flags("all");
    for gpu in [
        "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120",
    ] {
        assert!(
            all.iter().any(|f| f.ends_with(&format!("code={gpu}"))),
            "{gpu}"
        );
    }
    assert_eq!(
        all.last().unwrap(),
        "-gencode=arch=compute_120,code=compute_120"
    );
}

#[test]
fn anything_else_is_refused_with_what_is_taken() {
    for bad in [
        "",
        "89",
        "sm89",
        "sm_",
        "sm_8x",
        "compute_89",
        "sm_75,,sm_89",
        "sm_60",
    ] {
        let e = nvcc_arch_flags(bad).unwrap_err();
        assert!(e.contains("ATTUNELLM_CUDA_ARCH"), "{bad}: {e}");
    }
}
