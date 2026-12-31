//! The attention kernels, the packed matmuls and the delta rule run on the CPU, by an emulator of what they use of
//! CUDA (tests/emulator): no GPU needed. A block finds its shared memory full
//! of NaNs, which a GPU's holds now and then and no test on one can count on:
//! tensor-prefill multiplied by such a left-over and lost short prompts.
//! Needs an x86-64 machine and a C++20 compiler; without them nothing runs.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use std::path::PathBuf;
use std::process::Command;

use attunellm_core::{NumberFormat, QuantCode, QuantMatrix, f16_to_f32, f32_to_f16};

#[path = "../src/packed.rs"]
#[allow(dead_code)] // the crate uses the rest
mod packed;
use packed::pack;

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

/// The kernels' functions of assembly: name, parameters, emulated form.
const ASSEMBLY: [(&str, &str, &str); 9] = [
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
        "mma_16x16x8_rows",
        "float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1",
        "emu_mma(d, a0, a1, b0); emu_mma(d, a2, a3, b1);",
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
    (
        "p_mma",
        "const unsigned (&a)[4], __half2 b0, __half2 b1, float (&c)[4]",
        "unsigned w0, w1; memcpy(&w0, &b0, 4); memcpy(&w1, &b1, 4); emu_mma(c, a[0], a[1], w0); emu_mma(c, a[2], a[3], w1);",
    ),
    (
        "p_load_a",
        "unsigned (&a)[4], const __half* p",
        "emu_load<4, false>(a, p);",
    ),
];

/// A kernel file as C++ for the emulator: its few lines of assembly as calls
/// of their emulated forms, launches as calls of `emu_run`, and shared arrays
/// filled with NaNs by the thread that comes first.
fn for_the_emulator(source: &str) -> String {
    let mut s = source.to_string();
    for (name, params, body) in ASSEMBLY {
        let Some(from) = s
            .find(&format!("inline__ void {name}("))
            .or(s.find(&format!("inline void {name}(")))
        else {
            continue;
        };
        let from = s[..from].rfind("__device__").expect(name);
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

/// Builds the emulator with `kernels/{name}.cu`; `None` where there is no
/// compiler for it. ATTUNELLM_KERNELS names another folder of kernels, such
/// as a version of tools/kernel_lab, and its program is built there.
fn emulator(name: &str) -> Option<PathBuf> {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let others = std::env::var_os("ATTUNELLM_KERNELS").map(PathBuf::from);
    let out = (others.clone()).unwrap_or(PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
    let folder = others.unwrap_or(here.join("kernels"));
    let source = std::fs::read_to_string(folder.join(format!("{name}.cu"))).unwrap();
    let kernels = out.join(format!("{name}_emulated.cpp"));
    let program = out.join(format!("{name}_emulated"));
    std::fs::write(&kernels, for_the_emulator(&source)).unwrap();
    let compiler = std::env::var("CXX").unwrap_or_else(|_| "c++".to_string());
    let emulator = here.join("tests/emulator");
    let built = Command::new(&compiler)
        .args(["-std=c++20", "-O2", "-w", "-fpermissive", "-I"])
        .arg(&emulator)
        .arg("-I")
        .arg(&folder)
        .arg(format!("-DKERNELS=\"{}\"", kernels.display()))
        .arg(emulator.join(format!("{name}.cpp")))
        .arg("-o")
        .arg(&program)
        .output();
    let built = match built {
        Ok(built) => built,
        Err(e) => {
            println!("skipped: no {compiler} ({e})");
            return None;
        }
    };
    let said = String::from_utf8_lossy(&built.stderr);
    if said.contains("_Float16") && !built.status.success() {
        println!("skipped: {compiler} has no halves");
        return None;
    }
    assert!(built.status.success(), "{said}");
    Some(program)
}

#[test]
fn attention_kernels_run_right_whatever_shared_memory_holds() {
    let Some(program) = emulator("attention") else {
        return;
    };
    let ran = Command::new(&program).output().unwrap();
    let said = String::from_utf8_lossy(&ran.stdout);
    println!("{said}");
    assert!(ran.status.success(), "{said}{:?}", ran.status);
}

#[test]
fn recurrent_matrices_in_halves_stay_by_those_in_floats() {
    let Some(program) = emulator("deltanet") else {
        return;
    };
    let ran = Command::new(&program).output().unwrap();
    let said = String::from_utf8_lossy(&ran.stdout);
    println!("{said}");
    assert!(ran.status.success(), "{said}{:?}", ran.status);
}

/// One run of a kernel: the emulator's header, weights, activations, ids.
struct Case {
    what: String,
    header: [i32; 12],
    weights: Vec<u8>,
    x: Vec<f32>,
    ids: Vec<u32>,
    /// `rows` rows of `stride`, NaN where nothing is written.
    want: Vec<f32>,
    /// How far off a result may be.
    room: Vec<f32>,
}

/// `out[r] = w · x[r]` and what the kernels' f16 may round of it.
fn multiply(w: &[f32], x: &[f32], cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut both = (Vec::new(), Vec::new());
    for xr in x.chunks_exact(cols) {
        for wo in w.chunks_exact(cols) {
            let (mut sum, mut all) = (0.0f64, 0.0f64);
            for (a, b) in wo.iter().zip(xr) {
                sum += f64::from(a * b);
                all += f64::from((a * b).abs());
            }
            both.0.push(sum as f32);
            both.1.push(all as f32 * 1.5e-3 + 1e-6);
        }
    }
    both
}

/// The packed kernels, every code they read, against the matrices' values:
/// all the shapes of blocks `atl_matmul_p` launches, outputs that are a part
/// of a row, single rows looked up, and the experts of a mixture.
#[test]
fn packed_kernels_multiply_by_every_code() {
    let Some(program) = emulator("packed") else {
        return;
    };
    let mut cases = Vec::new();
    let (outs, cols) = (70, 256);
    let mut all: Vec<_> = (every_matrix().into_iter())
        .map(|(name, m)| {
            let (l, weights) = pack(&m).unwrap_or_else(|| panic!("{name}: not packed"));
            (name, m.dequantize(), l, weights)
        })
        .collect();
    let w: Vec<f32> = (0..outs * cols)
        .map(|i| f16_to_f32(f32_to_f16((i * 7919 % 2001) as f32 * 1e-3 - 1.0)))
        .collect();
    let (l, halves) = packed::pack_f16(&w, cols).unwrap();
    let bytes = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
    all.push(("f16".to_string(), w, l, bytes));
    for (name, w, l, weights) in all {
        let bias = l.bias_at.map_or(-1, |at| at as i32);
        let header = |what: i32, rows: usize, at: usize, stride: usize, experts: usize| {
            [
                what,
                l.code as i32,
                outs as i32,
                cols as i32,
                l.group as i32,
                l.scales_at as i32,
                bias,
                weights.len() as i32,
                rows as i32,
                at as i32,
                stride as i32,
                experts as i32,
            ]
        };
        let values = |rows: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| f32::from((i * 7919 % 255) as u8) / 128.0 - 1.0)
                .collect()
        };
        for rows in [1usize, 8, 11, 33, 64, 1024] {
            let x = values(rows);
            let (at, stride) = (3, outs + 5);
            let (some, spare) = multiply(&w, &x, cols);
            let mut want = vec![f32::NAN; rows * stride];
            let mut room = vec![0.0; rows * stride];
            for r in 0..rows {
                want[r * stride + at..][..outs].copy_from_slice(&some[r * outs..][..outs]);
                room[r * stride + at..][..outs].copy_from_slice(&spare[r * outs..][..outs]);
            }
            cases.push(Case {
                what: format!("{name}, {rows} rows"),
                header: header(0, rows, at, stride, 0),
                weights: weights.clone(),
                x,
                ids: Vec::new(),
                want,
                room,
            });
        }
        if l.code == packed::PackedCode::F16 {
            continue; // looked up, and as experts, by other kernels
        }
        let ids: Vec<u32> = vec![0, outs as u32 - 1, 9, 63];
        let want: Vec<f32> = (ids.iter())
            .flat_map(|&i| w[i as usize * cols..][..cols].to_vec())
            .collect();
        let largest = w.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        cases.push(Case {
            what: format!("{name}, looked up"),
            header: header(1, ids.len(), 0, cols, 0),
            weights: weights.clone(),
            x: Vec::new(),
            room: vec![largest * 1.5e-3; want.len()],
            want,
            ids,
        });
        // Two experts, the same matrix twice; tiles of 8, 1 and 3 pairs.
        let x = values(12);
        let (want, room) = multiply(&w, &x, cols);
        cases.push(Case {
            what: format!("{name}, experts"),
            header: header(2, 12, 3, outs, 2),
            weights: [&weights[..], &weights].concat(),
            x,
            ids: vec![1, 0, 8, 0, 8, 1, 1, 9, 3],
            want,
            room,
        });
    }
    let dir = program.parent().unwrap().to_path_buf();
    let parts = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = cases.len().div_ceil(parts);
    std::thread::scope(|s| {
        for (i, some) in cases.chunks(share).enumerate() {
            let (from, to) = (
                dir.join(format!("packed_{i}.in")),
                dir.join(format!("packed_{i}.out")),
            );
            let program = &program;
            s.spawn(move || run(program, some, &from, &to));
        }
    });
    println!("{} cases right", cases.len());
}

/// Runs `cases` and checks what comes back.
fn run(program: &PathBuf, cases: &[Case], from: &PathBuf, to: &PathBuf) {
    let mut bytes = Vec::new();
    for c in cases {
        bytes.extend(c.header.iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend(&c.weights);
        bytes.extend(c.x.iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend(c.ids.iter().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(from, bytes).unwrap();
    let ran = Command::new(program).arg(from).arg(to).output().unwrap();
    let said = String::from_utf8_lossy(&ran.stdout);
    assert!(ran.status.success(), "{said}{:?}", ran.status);
    let out = std::fs::read(to).unwrap();
    let mut words = out.chunks_exact(4).map(|b| [b[0], b[1], b[2], b[3]]);
    for c in cases {
        let status = i32::from_le_bytes(words.next().unwrap());
        assert_eq!(status, 0, "{}", c.what);
        for (i, (w, room)) in c.want.iter().zip(&c.room).enumerate() {
            let got = f32::from_le_bytes(words.next().unwrap());
            let right = if w.is_nan() {
                got.is_nan() // not this matrix's output: left alone
            } else {
                (got - w).abs() <= *room
            };
            assert!(right, "{} at {i}: {got}, not {w}", c.what);
        }
    }
    let _ = (std::fs::remove_file(from), std::fs::remove_file(to));
}

/// A matrix of each code and block format the kernels read, of random codes.
fn every_matrix() -> Vec<(String, QuantMatrix)> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 20) as u32
    };
    let mut all = Vec::new();
    let (rows, cols) = (70, 256);
    for code in QuantCode::SCALED {
        for group in [16, 32, 256] {
            if group == 16 && code != QuantCode::F4E2M1 {
                continue;
            }
            let blocks = rows * cols / group;
            let scales: Vec<f32> = (0..blocks)
                .map(|_| f16_to_f32(f32_to_f16((next() % 1000 + 1) as f32 * 1e-5)))
                .collect();
            let mut m = QuantMatrix {
                code,
                rows,
                cols,
                group,
                block_rows: 1,
                codes: (0..code.code_bytes(rows * cols).unwrap())
                    .map(|_| match (code, next() as u8) {
                        (QuantCode::F8E4M3, b) if b & 0x7F == 0x7F => b ^ 1,
                        (_, b) => b,
                    })
                    .collect(),
                zeros: Vec::new(),
                mins: Vec::new(),
                scales,
            };
            if code.has_zeros() {
                let top = if code == QuantCode::U4 { 16 } else { 256 };
                m.zeros = (0..blocks).map(|_| (next() % top) as u8).collect();
            }
            if code == QuantCode::U8Min {
                m.mins = m.scales.iter().map(|s| -100.0 * s).collect();
            }
            m.validate().unwrap();
            all.push((format!("{} by {group}", code.name()), m.clone()));
            if code == QuantCode::U4 {
                m.zeros.fill(8);
                all.push((format!("uint4 less 8 by {group}"), m));
            }
        }
    }
    for f in NumberFormat::ALL {
        let info = f.info();
        // Q2_K has no packed form; the other two are not GGUF's own.
        if info.block_values == 1 || matches!(f, NumberFormat::Q2_K | NumberFormat::Mxfp4) {
            continue;
        }
        // Where a block has its f16s.
        let halves: &[usize] = match f {
            NumberFormat::Nvfp4 => &[],
            NumberFormat::Q3_K => &[108],
            NumberFormat::Q6_K => &[208],
            NumberFormat::Q4_1 | NumberFormat::Q5_1 | NumberFormat::Q4_K | NumberFormat::Q5_K => {
                &[0, 2]
            }
            _ => &[0],
        };
        let mut codes: Vec<u8> = (0..f.bytes_for(rows * cols).unwrap())
            .map(|_| next() as u8)
            .collect();
        for block in codes.chunks_exact_mut(info.block_bytes) {
            if f == NumberFormat::Nvfp4 {
                block[..4].iter_mut().for_each(|d| *d %= 0x38);
            }
            for &at in halves {
                let d = f32_to_f16((next() % 1000) as f32 * 1e-5);
                block[at..at + 2].copy_from_slice(&d.to_le_bytes());
            }
        }
        let m = QuantMatrix::block_format(f, rows, cols, codes);
        all.push((format!("{f:?}"), m.as_scaled().unwrap_or(m)));
    }
    all
}
