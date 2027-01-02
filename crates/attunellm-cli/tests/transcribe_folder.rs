//! A Whisper folder transcribes an audio file as transformers does: the
//! tiny model (attunellm-model's make_whisper_fixtures.py), its 1 s windows
//! of speech.wav side by side, greedy until the end token.

use std::path::PathBuf;

use attunellm_cli::speech::{SpeechFront, SpeechModel, is_speech_model, open_model, transcribe};
use attunellm_cli::{Device, PrecisionChoice};
use attunellm_core::SamplingParams;
use attunellm_model::{Task, WhisperLayout};

fn crate_dir(parts: &[&str]) -> PathBuf {
    let mut p: PathBuf = [env!("CARGO_MANIFEST_DIR"), ".."].iter().collect();
    p.extend(parts);
    p
}

#[test]
fn a_whisper_folder_transcribes_a_file_as_transformers_does() {
    let dir = crate_dir(&["attunellm-model", "tests", "fixtures", "tiny_whisper"]);
    assert!(is_speech_model(&dir));
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(crate_dir(&[
            "attunellm-model",
            "tests",
            "fixtures",
            "tiny_whisper_ref.json",
        ]))
        .unwrap(),
    )
    .unwrap();
    let want = reference["transcript"].as_str().unwrap();
    let front = SpeechFront::open(&dir).unwrap();
    let wav = std::fs::read(crate_dir(&[
        "attunellm-audio",
        "tests",
        "fixtures",
        "speech.wav",
    ]))
    .unwrap();
    let samples = front.load_audio(&wav).unwrap();
    assert_eq!(samples.len(), 40_000);
    assert!((front.seconds(&samples) - 2.5).abs() < 1e-9);
    let layout = WhisperLayout {
        page_size: 16,
        max_batch: 4,
        max_tokens: 64,
        max_media: 2,
    };
    let (mut model, description) =
        open_model(&dir, Device::Cpu, PrecisionChoice::Auto, layout).unwrap();
    println!("{description}");
    // The same file twice: six windows, two encoded a step.
    let texts = transcribe(
        &mut model,
        &front,
        &[samples.clone(), samples],
        None,
        Task::Transcribe,
        SamplingParams::default(),
    )
    .unwrap();
    assert_eq!(texts, [want, want]);
}

#[test]
fn the_prompt_follows_the_generation_config() {
    let dir = crate_dir(&["attunellm-model", "tests", "fixtures", "tiny_whisper"]);
    let front = SpeechFront::open(&dir).unwrap();
    let mut next = 7;
    let requests = front
        .requests(
            &[0.0; 20_000],
            Some("en"),
            Task::Transcribe,
            SamplingParams::default(),
            || {
                next += 1;
                next
            },
        )
        .unwrap();
    // 1.25 s in 1 s windows.
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].id, 9);
    assert_eq!(requests[0].prompt, [1, 5, 6, 7]);
    assert_eq!(requests[0].stop, [2]);
    assert_eq!(requests[0].max_new, 28);
    let media = requests[0].media.as_ref().unwrap();
    assert_eq!((media.frames, media.bins), (100, 80));
    assert!(
        front
            .requests(
                &[0.0; 10],
                Some("fr"),
                Task::Transcribe,
                SamplingParams::default(),
                || 0
            )
            .is_err()
    );
    assert!(front.load_audio(b"not audio").is_err());
}

#[test]
fn a_qwen3_asr_folder_transcribes_a_file_as_transformers_does() {
    let dir = crate_dir(&["attunellm-model", "tests", "fixtures", "tiny_qwen3_asr"]);
    assert!(is_speech_model(&dir));
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(crate_dir(&[
            "attunellm-model",
            "tests",
            "fixtures",
            "tiny_qwen3_asr_ref.json",
        ]))
        .unwrap(),
    )
    .unwrap();
    let front = SpeechFront::open(&dir).unwrap();
    let wav = std::fs::read(crate_dir(&[
        "attunellm-audio",
        "tests",
        "fixtures",
        "speech.wav",
    ]))
    .unwrap();
    let samples = front.load_audio(&wav).unwrap();
    // The prompt: the chat template, the audio token once per row, the
    // forced language.
    let requests = front
        .requests(
            &samples,
            Some("en"),
            Task::Transcribe,
            SamplingParams::default(),
            || 0,
        )
        .unwrap();
    let want: Vec<u32> = serde_json::from_value(reference["a"]["prompt"].clone()).unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].prompt, want);
    assert_eq!(
        (requests[0].max_new, requests[0].stop.clone()),
        (10, vec![2, 3])
    );
    let layout = WhisperLayout {
        page_size: 16,
        max_batch: 4,
        max_tokens: 160,
        max_media: 2,
    };
    let (mut model, description) =
        open_model(&dir, Device::Cpu, PrecisionChoice::Auto, layout).unwrap();
    println!("{description}");
    let texts = transcribe(
        &mut model,
        &front,
        &[samples.clone(), samples],
        Some("en"),
        Task::Transcribe,
        SamplingParams::default(),
    )
    .unwrap();
    let text = reference["transcript"].as_str().unwrap();
    assert_eq!(texts, [text, text]);
    assert!(
        front
            .requests(
                &[0.0; 100],
                None,
                Task::Translate,
                SamplingParams::default(),
                || 0
            )
            .is_err()
    );
}

#[test]
fn a_hima_folder_writes_what_hima_writes() {
    let dir = crate_dir(&["attunellm-model", "tests", "fixtures", "tiny_hima"]);
    assert!(is_speech_model(&dir));
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(crate_dir(&[
            "attunellm-model",
            "tests",
            "fixtures",
            "tiny_hima_ref.json",
        ]))
        .unwrap(),
    )
    .unwrap();
    let front = SpeechFront::open(&dir).unwrap();
    let wav = std::fs::read(crate_dir(&[
        "attunellm-audio",
        "tests",
        "fixtures",
        "speech.wav",
    ]))
    .unwrap();
    let samples = front.load_audio(&wav).unwrap();
    let requests = front
        .requests(
            &samples,
            None,
            Task::Transcribe,
            SamplingParams::default(),
            || 0,
        )
        .unwrap();
    // [bos], then one place per bridged row and one for "now write".
    let rows = reference["a"]["rows"].as_u64().unwrap() as usize;
    assert_eq!(requests[0].prompt.len(), rows + 2);
    assert_eq!(requests[0].max_new, 57);
    assert!(requests[0].sampling.stop_loops);
    let layout = WhisperLayout {
        page_size: 16,
        max_batch: 4,
        max_tokens: 160,
        max_media: 2,
    };
    let (mut model, description) =
        open_model(&dir, Device::Cpu, PrecisionChoice::Auto, layout).unwrap();
    println!("{description}");
    let texts = transcribe(
        &mut model,
        &front,
        &[samples.clone(), samples],
        None,
        Task::Transcribe,
        SamplingParams::default(),
    )
    .unwrap();
    let text = reference["a"]["text"].as_str().unwrap();
    assert_eq!(texts, [text, text]);
}

/// The tiny Voxtral of make_voxtral_fixtures.py as a folder: its prompt is
/// mistral_common's (the language as `lang:en`), its features AttuneLLM's
/// own, and with the reference's 12 tokens it writes what transformers wrote.
#[test]
fn a_voxtral_folder_writes_what_transformers_writes() {
    use attunellm_core::{Event, Scheduler, SchedulerConfig, is_media_token};
    let dir = crate_dir(&["attunellm-model", "tests", "fixtures", "tiny_voxtral"]);
    assert!(is_speech_model(&dir));
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(crate_dir(&[
            "attunellm-model",
            "tests",
            "fixtures",
            "tiny_voxtral_ref.json",
        ]))
        .unwrap(),
    )
    .unwrap();
    let front = SpeechFront::open(&dir).unwrap();
    let wav = std::fs::read(crate_dir(&[
        "attunellm-audio",
        "tests",
        "fixtures",
        "speech.wav",
    ]))
    .unwrap();
    let samples = front.load_audio(&wav).unwrap();
    let mut requests = front
        .requests(
            &samples,
            Some("en"),
            Task::Transcribe,
            SamplingParams::default(),
            || 0,
        )
        .unwrap();
    assert_eq!(requests.len(), 1);
    let want: Vec<u32> = serde_json::from_value(reference["a"]["prompt"].clone()).unwrap();
    // The clip's tokens are known by its content, and stand where [AUDIO] does.
    let audio = |t: &u32| if is_media_token(*t) { 24 } else { *t };
    let prompt: Vec<u32> = requests[0].prompt.iter().map(audio).collect();
    assert_eq!(prompt, want);
    // Without a language, no `lang:` tokens.
    let auto = front
        .requests(
            &samples,
            None,
            Task::Transcribe,
            SamplingParams::default(),
            || 0,
        )
        .unwrap();
    assert_eq!(auto[0].prompt.len(), want.len() - 1);
    let layout = WhisperLayout {
        page_size: 16,
        max_batch: 4,
        max_tokens: 1600,
        max_media: 2,
    };
    let (model, description) =
        open_model(&dir, Device::Cpu, PrecisionChoice::Auto, layout).unwrap();
    println!("{description}");
    let SpeechModel::Generative(mut model) = model else {
        panic!("Voxtral writes token by token");
    };
    let mut request = requests.remove(0);
    request.max_new = 12;
    let mut s = Scheduler::new(SchedulerConfig::for_model(model.as_ref()));
    s.submit(request).unwrap();
    let mut tokens = Vec::new();
    while !s.is_idle() {
        for e in s.step(model.as_mut()).unwrap() {
            if let Event::Finished { tokens: t, .. } = e {
                tokens = t.clone();
            }
        }
    }
    let want: Vec<u32> = serde_json::from_value(reference["a"]["tokens"].clone()).unwrap();
    assert_eq!(tokens, want);
    let text: Vec<String> = want.iter().map(|t| format!("w{t}")).collect();
    assert_eq!(front.text(&tokens, 12).unwrap(), text.join(" "));
}

/// The tiny Voxtral Realtime of make_voxtral_realtime_fixtures.py as a folder,
/// with mistral-common's silences and AttuneLLM's own features.
#[test]
fn a_realtime_folder_writes_what_transformers_writes() {
    let dir = crate_dir(&[
        "attunellm-model",
        "tests",
        "fixtures",
        "tiny_voxtral_realtime",
    ]);
    assert!(is_speech_model(&dir));
    let text = std::fs::read_to_string(dir.with_file_name("tiny_voxtral_realtime_ref.json"));
    let reference: serde_json::Value = serde_json::from_str(&text.unwrap()).unwrap();
    let want = &reference["a"];
    let front = SpeechFront::open(&dir).unwrap();
    let audio = crate_dir(&["attunellm-audio", "tests", "fixtures", "speech.wav"]);
    let samples = front.load_audio(&std::fs::read(audio).unwrap()).unwrap();
    let plain = SamplingParams::default;
    let requests = front.requests(&samples, None, Task::Transcribe, plain(), || 0);
    let requests = requests.unwrap();
    assert_eq!(requests.len(), 1);
    let ids: Vec<u32> = serde_json::from_value(want["prompt"].clone()).unwrap();
    assert_eq!(requests[0].prompt, ids);
    let frames = requests[0].media.as_ref().unwrap().frames;
    assert_eq!(frames, want["frames"].as_u64().unwrap() as usize);
    let layout = WhisperLayout {
        page_size: 16,
        max_batch: 2,
        max_tokens: 64,
        max_media: 1,
    };
    let (mut model, description) =
        open_model(&dir, Device::Cpu, PrecisionChoice::Auto, layout).unwrap();
    println!("{description}");
    let clips = [samples.clone(), samples];
    let texts = transcribe(&mut model, &front, &clips, None, Task::Transcribe, plain()).unwrap();
    // The signs for silence and for a new word are no words.
    let tokens: Vec<u32> = serde_json::from_value(want["tokens"].clone()).unwrap();
    let words = tokens
        .iter()
        .filter(|t| !(0..=4).contains(*t) && !(24..=25).contains(*t));
    let words: Vec<_> = (words.filter(|t| !(32..=33).contains(*t)))
        .map(|t| format!("w{t}"))
        .collect();
    assert_eq!(texts, [words.join(" "), words.join(" ")]);
}

/// A Parakeet CTC folder (make_parakeet_fixtures.py): NeMo's features of
/// speech.wav, the encoder and greedy CTC, as transformers' ParakeetForCTC.
#[test]
fn a_parakeet_folder_transcribes_a_file_as_transformers_does() {
    let dir = crate_dir(&["attunellm-model", "tests", "fixtures", "tiny_parakeet"]);
    assert!(is_speech_model(&dir));
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(crate_dir(&[
            "attunellm-model",
            "tests",
            "fixtures",
            "tiny_parakeet_ref.json",
        ]))
        .unwrap(),
    )
    .unwrap();
    let ids: Vec<u32> = serde_json::from_value(reference["a"]["ids"].clone()).unwrap();
    let want = ids
        .iter()
        .map(|i| format!("p{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let front = SpeechFront::open(&dir).unwrap();
    let wav = std::fs::read(crate_dir(&[
        "attunellm-audio",
        "tests",
        "fixtures",
        "speech.wav",
    ]))
    .unwrap();
    let samples = front.load_audio(&wav).unwrap();
    let requests = front
        .requests(
            &samples,
            None,
            Task::Transcribe,
            SamplingParams::default(),
            || 0,
        )
        .unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].media.as_ref().unwrap().frames, 250);
    let layout = WhisperLayout {
        page_size: 16,
        max_batch: 4,
        max_tokens: 64,
        max_media: 2,
    };
    let (mut model, description) =
        open_model(&dir, Device::Cpu, PrecisionChoice::Auto, layout).unwrap();
    println!("{description}");
    let texts = transcribe(
        &mut model,
        &front,
        &[samples.clone(), samples],
        None,
        Task::Transcribe,
        SamplingParams::default(),
    )
    .unwrap();
    assert_eq!(texts, [want.clone(), want]);
}

/// A Parakeet TDT folder (make_transducer_fixtures.py): the pieces
/// transformers' generate writes for speech.wav, as text.
#[test]
fn a_parakeet_tdt_folder_transcribes_a_file_as_transformers_does() {
    tdt_folder("tiny_parakeet_tdt", "tdt");
}

/// A folder laid out as parakeet-tdt-0.6b-v3: no biases, no input scale, and
/// the feature settings only in processor_config.json.
#[test]
fn a_v3_style_tdt_folder_transcribes_a_file_as_transformers_does() {
    tdt_folder("tiny_parakeet_tdt_nobias", "tdt_nobias");
}

fn tdt_folder(folder: &str, kind: &str) {
    let dir = crate_dir(&["attunellm-model", "tests", "fixtures", folder]);
    assert!(is_speech_model(&dir));
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(crate_dir(&[
            "attunellm-model",
            "tests",
            "fixtures",
            "tiny_transducer_ref.json",
        ]))
        .unwrap(),
    )
    .unwrap();
    let ids: Vec<u32> = serde_json::from_value(reference[kind]["a"]["pieces"].clone()).unwrap();
    let want = ids
        .iter()
        .map(|i| format!("p{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let front = SpeechFront::open(&dir).unwrap();
    let wav = std::fs::read(crate_dir(&[
        "attunellm-audio",
        "tests",
        "fixtures",
        "speech.wav",
    ]))
    .unwrap();
    let samples = front.load_audio(&wav).unwrap();
    let layout = WhisperLayout {
        page_size: 16,
        max_batch: 4,
        max_tokens: 64,
        max_media: 2,
    };
    let (mut model, description) =
        open_model(&dir, Device::Cpu, PrecisionChoice::Auto, layout).unwrap();
    println!("{description}");
    assert!(description.contains("TDT"));
    let texts = transcribe(
        &mut model,
        &front,
        &[samples.clone(), samples],
        None,
        Task::Transcribe,
        SamplingParams::default(),
    )
    .unwrap();
    assert_eq!(texts, [want.clone(), want]);
}

/// wav2vec2 folders (make_wav2vec2_fixtures.py), base-style and MMS-style:
/// the samples normalized, the characters of vocab.json, as transformers'
/// processor decodes them.
#[test]
fn wav2vec2_folders_transcribe_a_file_as_transformers_does() {
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(crate_dir(&[
            "attunellm-model",
            "tests",
            "fixtures",
            "tiny_wav2vec2_ref.json",
        ]))
        .unwrap(),
    )
    .unwrap();
    let wav = std::fs::read(crate_dir(&[
        "attunellm-audio",
        "tests",
        "fixtures",
        "speech.wav",
    ]))
    .unwrap();
    for folder in ["tiny_wav2vec2", "tiny_wav2vec2_stable"] {
        let dir = crate_dir(&["attunellm-model", "tests", "fixtures", folder]);
        assert!(is_speech_model(&dir));
        let front = SpeechFront::open(&dir).unwrap();
        let samples = front.load_audio(&wav).unwrap();
        let layout = WhisperLayout {
            page_size: 16,
            max_batch: 4,
            max_tokens: 64,
            max_media: 2,
        };
        let (mut model, description) =
            open_model(&dir, Device::Cpu, PrecisionChoice::Auto, layout).unwrap();
        println!("{description}");
        let texts = transcribe(
            &mut model,
            &front,
            &[samples.clone(), samples],
            None,
            Task::Transcribe,
            SamplingParams::default(),
        )
        .unwrap();
        let want = reference[folder]["a"]["text"].as_str().unwrap();
        assert_eq!(texts, [want, want], "{folder}");
    }
}
