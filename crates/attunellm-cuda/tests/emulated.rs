//! The attention kernels run on the CPU, by an emulator of what they use of
//! CUDA (tests/emulator): no GPU needed. A block finds its shared memory full
//! of NaNs, which a GPU's holds now and then and no test on one can count on:
//! tensor-prefill multiplied by such a left-over and lost short prompts.
//! Needs an x86-64 machine and a C++20 compiler; without them nothing runs.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use std::path::PathBuf;
use std::process::Command;

/// From `open`, the index past the bracket that closes the one there.
fn closing(s: &str, open: usize, pair: (char, char)) -> usize {
    let mut depth = 0;
    for (i, c) in s[open..].char_indices() {
        if c == pair.0 {
            depth += 1;
        } else if c == pair.1 {
            depth -= 1;
            if depth == 0 {
                return open + i + 1;
            }
        }
    }
    panic!("no closing {}", pair.1);
}

/// Where the kernel's name at the end of `s` starts, its template arguments
/// after it.
fn kernel_name(s: &str) -> usize {
    let mut depth = 0;
    for (i, c) in s.char_indices().rev() {
        match c {
            '>' => depth += 1,
            '<' => depth -= 1,
            c if depth == 0 && !c.is_alphanumeric() && c != '_' => return i + c.len_utf8(),
            _ => {}
        }
    }
    0
}

/// `attention.cu` as C++ for the emulator: its few lines of assembly as calls
/// of their emulated forms, launches as calls of `emu_run`, and shared arrays
/// filled with NaNs by the thread that comes first.
fn for_the_emulator(source: &str) -> String {
    let mut s = source.to_string();
    for (name, params, body) in [
        (
            "mma_16x8x8",
            "float& d0, float& d1, unsigned a, unsigned b, float c0, float c1",
            "float d[4] = {c0, c1, 0, 0}; emu_mma(d, a, 0u, b); d0 = d[0]; d1 = d[1];",
        ),
        (
            "mma_16x8x8_rows",
            "float (&d)[4], unsigned a0, unsigned a1, unsigned b",
            "emu_mma(d, a0, a1, b);",
        ),
        (
            "ldmatrix_x4",
            "unsigned (&r)[4], const __half* row",
            "emu_load<4, false>(r, row);",
        ),
        (
            "ldmatrix_x2",
            "unsigned (&r)[4], const __half* row",
            "emu_load<2, false>(r, row);",
        ),
        (
            "ldmatrix_x4_trans",
            "unsigned (&r)[4], const __half* row",
            "emu_load<4, true>(r, row);",
        ),
        (
            "ldmatrix_x2_trans",
            "unsigned (&r)[4], const __half* row",
            "emu_load<2, true>(r, row);",
        ),
    ] {
        let from = s
            .find(&format!("__device__ inline void {name}("))
            .expect(name);
        let to = closing(&s, from + s[from..].find('{').unwrap(), ('{', '}'));
        s.replace_range(
            from..to,
            &format!("inline void {name}({params}) {{ {body} }}"),
        );
    }
    assert!(
        !s.contains("asm volatile"),
        "assembly without an emulated form"
    );
    s = s.replace("extern __shared__", "extern");
    let filled = |line: &str| {
        let t = line.trim_start().strip_prefix("__shared__ ")?;
        let name = t[..t.find(['[', ';'])?].rsplit(' ').next()?;
        Some(format!(
            "{line} if (threadIdx.x == 0) memset((void*)&{name}, 0xff, sizeof {name});"
        ))
    };
    s = (s.lines())
        .map(|l| match l.split_once("//") {
            Some((code, _)) if code.contains("__shared__ ") => code.trim_end().to_string(),
            _ => l.to_string(),
        })
        .map(|l| filled(&l).unwrap_or(l) + "\n")
        .collect();
    // name<..><<<grid, threads, bytes, stream>>>(args)
    while let Some(at) = s.find("<<<") {
        let name = kernel_name(&s[..at]);
        let args = at + s[at..].find(">>>(").unwrap();
        let end = closing(&s, args + 3, ('(', ')'));
        let config = s[at + 3..args]
            .strip_suffix(", g_stream")
            .expect("the one stream");
        let call = format!(
            "emu_run({config}, [&]() {{ {}{}; }})",
            &s[name..at],
            &s[args + 3..end]
        );
        s.replace_range(name..end, &call);
    }
    s
}

#[test]
fn attention_kernels_run_right_whatever_shared_memory_holds() {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source = std::fs::read_to_string(here.join("kernels/attention.cu")).unwrap();
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let (kernels, program) = (
        out.join("attention_emulated.cpp"),
        out.join("attention_emulated"),
    );
    std::fs::write(&kernels, for_the_emulator(&source)).unwrap();
    let compiler = std::env::var("CXX").unwrap_or_else(|_| "c++".to_string());
    let emulator = here.join("tests/emulator");
    let built = Command::new(&compiler)
        .args(["-std=c++20", "-O2", "-w", "-fpermissive", "-I"])
        .arg(&emulator)
        .arg("-I")
        .arg(here.join("kernels"))
        .arg(format!("-DKERNELS=\"{}\"", kernels.display()))
        .arg(emulator.join("main.cpp"))
        .arg("-o")
        .arg(&program)
        .output();
    let built = match built {
        Ok(built) => built,
        Err(e) => return println!("skipped: no {compiler} ({e})"),
    };
    let said = String::from_utf8_lossy(&built.stderr);
    if said.contains("_Float16") {
        return println!("skipped: {compiler} has no halves");
    }
    assert!(built.status.success(), "{said}");
    let ran = Command::new(&program).output().unwrap();
    let said = String::from_utf8_lossy(&ran.stdout);
    println!("{said}");
    assert!(ran.status.success(), "{said}{:?}", ran.status);
}
