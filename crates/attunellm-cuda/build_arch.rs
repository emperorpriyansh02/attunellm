// The nvcc flags for `ATTUNELLM_CUDA_ARCH`, shared by build.rs and
// tests/build_arch.rs (the build script itself has no tests).

/// The GPUs `ATTUNELLM_CUDA_ARCH=all` builds for: Turing (T4, sm_75), Ampere
/// (A100 sm_80, A10 and RTX 30 sm_86), Ada (L4, L40, RTX 40, sm_89), Hopper
/// (H100, sm_90) and Blackwell (B200 sm_100, RTX PRO 6000 and RTX 50,
/// sm_120). sm_100 and sm_120 need CUDA 12.8 or newer.
pub const ALL_ARCHS: [&str; 7] = [
    "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120",
];

/// The oldest GPU the kernels run on: they use ldmatrix and mma.m16n8k8.
pub const MIN_ARCH: u32 = 75;

/// nvcc's architecture flags for `spec`: `native` (the GPU in this machine),
/// one GPU (`sm_89`), a comma-separated list (`sm_75,sm_89,sm_120`) or `all`
/// (`ALL_ARCHS`). One GPU builds for it alone; a list builds machine code for
/// each and PTX for the newest, which later GPUs compile when they load it.
pub fn nvcc_arch_flags(spec: &str) -> Result<Vec<String>, String> {
    let spec = spec.trim();
    if spec == "native" {
        return Ok(vec!["-arch=native".to_string()]);
    }
    let names: Vec<&str> = if spec == "all" {
        ALL_ARCHS.to_vec()
    } else {
        spec.split(',').map(str::trim).collect()
    };
    let mut numbers = Vec::with_capacity(names.len());
    for name in &names {
        let number = name
            .strip_prefix("sm_")
            .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|n| n.parse::<u32>().ok())
            .filter(|&n| n >= MIN_ARCH)
            .ok_or_else(|| {
                format!(
                    "ATTUNELLM_CUDA_ARCH={spec:?}: {name:?} is not a GPU from sm_{MIN_ARCH} on; \
                     use native, one GPU (sm_89), a list (sm_75,sm_89,sm_120) or all"
                )
            })?;
        numbers.push(number);
    }
    if numbers.len() == 1 && spec != "all" {
        return Ok(vec![format!("-arch=sm_{}", numbers[0])]);
    }
    numbers.sort_unstable();
    numbers.dedup();
    let mut flags: Vec<String> = numbers
        .iter()
        .map(|n| format!("-gencode=arch=compute_{n},code=sm_{n}"))
        .collect();
    let newest = numbers[numbers.len() - 1];
    flags.push(format!(
        "-gencode=arch=compute_{newest},code=compute_{newest}"
    ));
    Ok(flags)
}
