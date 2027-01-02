//! Pictures and sound in a chat, on the host's side: from what a client sends
//! (a file in base64, or a link where the server may follow it) to the tokens
//! of the prompt and the rows the model's towers read.
//!
//! Inside the server a picture or clip stands in its message's text as a mark
//! of characters no text has (`mark`). The chat template gets it as a part of
//! type `image` or `audio` and writes the model's own sign for it, which
//! `prompt` turns into what the model was trained to read around one.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use attunellm_audio::{LogMel, UsmMel};
use attunellm_core::{Media, Piece, PieceKind, is_media_token, media_token};
use attunellm_image::{Filter, PictureReader, Size};
use attunellm_model::gemma4_sight::{Hearing, MOST_SOUND};
use attunellm_model::{
    EarShape, Gemma3nSightConfig, Gemma4SightConfig, PixtralConfig, QwenEyeConfig, SiglipConfig,
    VoxtralConfig,
};
use serde_json::{Value, json};

/// Around the kind and number of a picture or clip in a text: private
/// characters, which are taken out of what clients write.
const OPEN: char = '\u{F4A01}';
const CLOSE: char = '\u{F4A02}';

/// The most bytes of a file.
const MOST_BYTES: u64 = 64 << 20;
/// How long a server may take to send one.
const PATIENCE: Duration = Duration::from_secs(20);

/// What a file is sent as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Medium {
    Picture,
    Sound,
}

/// A picture or clip a client sent: the link to its file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    pub medium: Medium,
    pub url: String,
}

/// The place of file `k` of a request in a message's text.
pub fn mark(kind: Medium, k: usize) -> String {
    let kind = match kind {
        Medium::Picture => 'p',
        Medium::Sound => 's',
    };
    format!("{OPEN}{kind}{k}{CLOSE}")
}

/// A client's text, without characters that would be a mark.
pub fn unmarked(text: &str) -> String {
    text.replace([OPEN, CLOSE], "")
}

/// The files marked in `text`, in order.
pub fn marked(text: &str) -> Vec<usize> {
    let after = text.split(OPEN).skip(1);
    after
        .filter_map(|t| t.split_once(CLOSE)?.0.get(1..)?.parse().ok())
        .collect()
}

/// Whether any picture or clip is marked in `text`.
pub fn has_marks(text: &str) -> bool {
    text.contains(OPEN)
}

/// A message's content as the parts a chat template reads: its texts, its
/// pictures and its sound.
pub fn parts(text: &str) -> Vec<Value> {
    let said = |t: &str| (!t.is_empty()).then(|| json!({"type": "text", "text": t}));
    let mut pieces = text.split(OPEN);
    let mut parts: Vec<Value> = pieces.next().and_then(said).into_iter().collect();
    for piece in pieces {
        let kind = match piece.starts_with('s') {
            true => "audio",
            false => "image",
        };
        parts.push(json!({"type": kind}));
        parts.extend(piece.split_once(CLOSE).and_then(|(_, after)| said(after)));
    }
    parts
}

/// A picture or clip ready for the model: the rows its tower reads, and a
/// number its content is known by while the server runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Shown {
    pub kind: PieceKind,
    pub features: Vec<f32>,
    pub rows: usize,
    pub width: usize,
    pub tokens: usize,
    /// The tokens of a line of it, where each ends with one of the text's.
    line: usize,
    key: u64,
}

/// What stands for a picture or clip in a prompt.
#[derive(Clone, Debug)]
struct Place {
    /// What the chat template writes for one.
    sign: &'static str,
    /// What a prompt holds instead, with one `soft` for all of its tokens.
    written: &'static str,
    soft: u32,
    /// The token that closes it, where its rows are the tower's too.
    close: Option<u32>,
    /// The tokens of the text that end its lines, and its last.
    ends: Option<[u32; 2]>,
}

/// How a model wants pictures: how to cut them, and into how many tokens.
#[derive(Clone, Debug)]
struct Pictures {
    reader: PictureReader,
    tokens: Tokens,
    place: Place,
}

/// The tokens of a picture.
#[derive(Clone, Copy, Debug)]
enum Tokens {
    /// One for each square of so many patches a side.
    Squares(usize),
    /// The same, and one that ends each line.
    Lines(usize),
    Always(usize),
}

/// How a model wants sound.
#[derive(Clone, Debug)]
struct Sounds {
    form: SoundForm,
    /// The tokens of every clip, where they do not go by its length.
    always: Option<usize>,
    place: Place,
}

#[derive(Clone, Debug)]
enum SoundForm {
    /// So many samples a token.
    Samples(usize),
    /// Log-mel frames, for a tower that makes rows of them.
    Mel(Arc<UsmMel>, Arc<EarShape>),
    /// Whisper's log-mel frames of whole windows, each so many tokens.
    Windows(Arc<LogMel>, usize),
}

/// Samples a second of sound that is read as it is.
const RATE: u32 = 16_000;

/// How a model wants pictures and sound, whichever it takes.
#[derive(Clone, Debug)]
pub struct Sight {
    pictures: Option<Pictures>,
    sounds: Option<Sounds>,
    /// `Media::whole_prompt`.
    whole_prompt: bool,
    /// `Media::splits`.
    splits: bool,
    /// `Media::places`.
    places: usize,
    /// Whether to fetch files from `http` links.
    fetches: bool,
}

/// The base64 alphabet's values.
fn base64_value(b: u8) -> Option<u32> {
    Some(u32::from(match b {
        b'A'..=b'Z' => b - b'A',
        b'a'..=b'z' => b - b'a' + 26,
        b'0'..=b'9' => b - b'0' + 52,
        b'+' | b'-' => 62,
        b'/' | b'_' => 63,
        _ => return None,
    }))
}

/// Bytes from base64, of either alphabet, with or without padding.
pub fn from_base64(text: &str) -> Option<Vec<u8>> {
    let text = text.trim_end_matches(['=', '\n', '\r', ' ']);
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 2);
    let (mut bits, mut held) = (0u32, 0);
    for b in text.bytes().filter(|b| !b.is_ascii_whitespace()) {
        bits = bits << 6 | base64_value(b)?;
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
        }
    }
    (held < 6).then_some(out)
}

/// The file behind a link.
fn file(url: &str, fetches: bool) -> Result<Vec<u8>, String> {
    if let Some(data) = url.strip_prefix("data:") {
        let (kind, data) = data.split_once(',').unwrap_or(("", data));
        if !kind.is_empty() && !kind.ends_with(";base64") {
            return Err("a data: link must hold base64".to_string());
        }
        return from_base64(data).ok_or_else(|| "the base64 of a file is broken".to_string());
    }
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("a picture or sound must be a data: or http(s): link".to_string());
    }
    if !fetches {
        return Err(
            "this server fetches no files: send them as data: links, or start it with --fetch-media"
                .to_string(),
        );
    }
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(PATIENCE))
        .build()
        .new_agent();
    let mut answer = (agent.get(url).call()).map_err(|e| format!("fetching a file: {e}"))?;
    let mut bytes = Vec::new();
    let mut body = answer.body_mut().as_reader().take(MOST_BYTES + 1);
    (body.read_to_end(&mut bytes)).map_err(|e| format!("fetching a file: {e}"))?;
    if bytes.len() as u64 > MOST_BYTES {
        return Err(format!("a file of more than {} MB", MOST_BYTES >> 20));
    }
    Ok(bytes)
}

/// The signs of a family's pictures and sound: what its template writes, what
/// a prompt holds, and the token for each row.
struct Signs([&'static str; 3], Option<&'static str>);

const GEMMA3: Signs = Signs(
    [
        "<start_of_image>",
        "\n\n<start_of_image><image_soft_token><end_of_image>\n\n",
        "<image_soft_token>",
    ],
    None,
);
const PALIGEMMA: Signs = Signs(["<image>", "<image>", "<image>"], None);
/// The tokens that close Gemma 3n's are the pieces' own (`gemma3n_sight`).
const GEMMA3N: Signs = Signs(
    [
        "<image_soft_token>",
        "\n\n<start_of_image><image_soft_token>\n\n",
        "<image_soft_token>",
    ],
    Some("<end_of_image>"),
);
const GEMMA3N_SOUND: Signs = Signs(
    [
        "<audio_soft_token>",
        "\n\n<start_of_audio><audio_soft_token>\n\n",
        "<audio_soft_token>",
    ],
    Some("<end_of_audio>"),
);
const GEMMA4: Signs = Signs(
    ["<|image|>", "<|image><|image|><image|>", "<|image|>"],
    None,
);
/// A line of `[IMG]`s ends with `[IMG_BREAK]`, the last with `[IMG_END]`.
const MISTRAL: Signs = Signs(["[IMG]", "[IMG]", "[IMG]"], None);
const GEMMA4_SOUND: Signs = Signs(
    ["<|audio|>", "<|audio><|audio|><audio|>", "<|audio|>"],
    None,
);

/// Its template writes what stands around a picture.
const QWEN: Signs = Signs(["<|image_pad|>", "<|image_pad|>", "<|image_pad|>"], None);
/// Its template writes what stands before a clip.
const VOXTRAL: Signs = Signs(["[AUDIO]", "[AUDIO]", "[AUDIO]"], None);
/// The most windows of 30 s in a clip: 20 minutes, 15,000 tokens.
const MOST_WINDOWS: usize = 40;

impl Signs {
    fn place(&self, encode: &impl Fn(&str) -> Option<Vec<u32>>) -> Result<Place, String> {
        let Signs([sign, written, soft], close) = *self;
        let token = |text: &str| match encode(text).as_deref() {
            Some([id]) => Ok(*id),
            _ => Err(format!("the tokenizer has no `{text}`")),
        };
        Ok(Place {
            sign,
            written,
            soft: token(soft)?,
            close: close.map(token).transpose()?,
            ends: None,
        })
    }
}

impl Sight {
    /// How the model in `dir` wants pictures and sound; None for one that
    /// reads text alone.
    pub fn open(
        dir: &Path,
        encode: impl Fn(&str) -> Option<Vec<u32>>,
    ) -> Result<Option<Self>, String> {
        let config = crate::sight_config(dir).map_err(|e| e.to_string())?;
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
        let settings = read("preprocessor_config.json").or_else(|| read("processor_config.json"));
        let wrong = |e: attunellm_image::PictureError| format!("the picture settings: {e}");
        if let Some(eye) = SiglipConfig::from_json(&config).map_err(|e| e.to_string())? {
            let side = json!({"height": eye.image_size, "width": eye.image_size});
            // Or what the family's processors do by themselves.
            let filter = if eye.normed { 2 } else { 3 };
            let settings =
                settings.unwrap_or_else(|| json!({"size": side, "resample": filter}).to_string());
            let reader = PictureReader::from_json(&settings, eye.patch_size).map_err(wrong)?;
            if reader.size != Size::Square(eye.image_size) {
                return Err(format!(
                    "pictures of {:?} for a tower of {} pixels a side",
                    reader.size, eye.image_size
                ));
            }
            let signs = if eye.normed { GEMMA3 } else { PALIGEMMA };
            return Ok(Some(Self {
                pictures: Some(Pictures {
                    reader,
                    tokens: Tokens::Squares(eye.pool),
                    place: signs.place(&encode)?,
                }),
                sounds: None,
                whole_prompt: eye.whole_prompt,
                splits: false,
                places: 0,
                fetches: false,
            }));
        }
        let mel = |ear: &EarShape| {
            let mel = UsmMel::from_json(settings.as_deref().unwrap_or("{}"));
            let mel = mel.map_err(|e| e.to_string())?;
            Ok::<_, String>(SoundForm::Mel(Arc::new(mel), Arc::new(ear.clone())))
        };
        if let Some(c) = Gemma3nSightConfig::from_json(&config).map_err(|e| e.to_string())? {
            let side = json!({"height": c.side, "width": c.side});
            let usual = || json!({"size": side, "resample": 2, "do_normalize": false}).to_string();
            let text = settings.clone().unwrap_or_else(usual);
            let mut reader = PictureReader::from_json(&text, 1).map_err(wrong)?;
            if reader.size != Size::Square(c.side) {
                return Err(format!(
                    "pictures of {:?} for a tower of {} pixels a side",
                    reader.size, c.side
                ));
            }
            // Its network reads values from 0 to 1.
            (reader.mean, reader.std) = ([0.0; 3], [1.0; 3]);
            let [picture, clip] = c.piece_tokens();
            return Ok(Some(Self {
                pictures: Some(Pictures {
                    reader,
                    tokens: Tokens::Always(picture),
                    place: GEMMA3N.place(&encode)?,
                }),
                sounds: Some(Sounds {
                    form: mel(&c.ear)?,
                    always: Some(clip),
                    place: GEMMA3N_SOUND.place(&encode)?,
                }),
                whole_prompt: false,
                splits: false,
                places: 0,
                fetches: false,
            }));
        }
        if let Some(c) = PixtralConfig::from_json(&config).map_err(|e| e.to_string())? {
            let usual = json!({
                "size": {"longest_edge": c.image_size}, "resample": 3,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
            });
            let text = settings.unwrap_or_else(|| usual.to_string());
            let mut reader = PictureReader::from_json(&text, c.patch_size).map_err(wrong)?;
            let Size::Longest { side, .. } = reader.size else {
                return Err(format!("pictures of {:?} for this model", reader.size));
            };
            reader.size = Size::Longest {
                side: side.min(c.image_size),
                step: c.patch_size * c.pool,
            };
            let token = |text: &str| match encode(text).as_deref() {
                Some([id]) => Ok(*id),
                _ => Err(format!("the tokenizer has no `{text}`")),
            };
            return Ok(Some(Self {
                pictures: Some(Pictures {
                    reader,
                    tokens: Tokens::Lines(c.pool),
                    place: Place {
                        ends: Some([token("[IMG_BREAK]")?, token("[IMG_END]")?]),
                        ..MISTRAL.place(&encode)?
                    },
                }),
                sounds: None,
                whole_prompt: false,
                splits: true,
                places: 0,
                fetches: false,
            }));
        }
        if let Some(c) = QwenEyeConfig::from_json(&config).map_err(|e| e.to_string())? {
            return Ok(Some(Self {
                pictures: Some(Pictures {
                    reader: qwen_reader(&c, settings.as_deref())?,
                    tokens: Tokens::Squares(c.pool),
                    place: QWEN.place(&encode)?,
                }),
                sounds: None,
                whole_prompt: false,
                splits: true,
                places: c.pool,
                fetches: false,
            }));
        }
        if VoxtralConfig::is_voxtral(&config) {
            let c = VoxtralConfig::from_json(&config).map_err(|e| e.to_string())?;
            let mel = LogMel::whisper(c.encoder.n_mels, crate::speech::WINDOW_SECONDS);
            return Ok(Some(Self {
                pictures: None,
                sounds: Some(Sounds {
                    form: SoundForm::Windows(Arc::new(mel), c.tokens_per_window()),
                    always: None,
                    place: VOXTRAL.place(&encode)?,
                }),
                whole_prompt: false,
                splits: true,
                places: 0,
                fetches: false,
            }));
        }
        let Some(c) = Gemma4SightConfig::from_json(&config).map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        let (patch, pool) = c.patch();
        let mut reader = PictureReader {
            size: Size::Patches {
                most: c.most * pool * pool,
                pool,
            },
            patch,
            filter: Filter::Bicubic,
            mean: [0.5; 3],
            std: [0.5; 3],
        };
        if pool == 1 {
            // Read as they are, without a tower.
            (reader.mean, reader.std) = ([0.0; 3], [1.0; 3]);
        }
        let sounds = match &c.ear {
            Some(ear) => Some(Sounds {
                form: match ear {
                    Hearing::Samples(n) => SoundForm::Samples(*n),
                    Hearing::Tower(ear) => mel(ear)?,
                },
                always: None,
                place: GEMMA4_SOUND.place(&encode)?,
            }),
            None => None,
        };
        Ok(Some(Self {
            pictures: Some(Pictures {
                reader,
                tokens: Tokens::Squares(pool),
                place: GEMMA4.place(&encode)?,
            }),
            sounds,
            whole_prompt: false,
            splits: false,
            places: 0,
            fetches: false,
        }))
    }

    /// The same, which fetches files from `http` links if so told.
    pub fn fetching(self, fetches: bool) -> Self {
        Self { fetches, ..self }
    }

    /// Whether the model takes files of this kind.
    pub fn takes(&self, kind: Medium) -> bool {
        match kind {
            Medium::Picture => self.pictures.is_some(),
            Medium::Sound => self.sounds.is_some(),
        }
    }

    fn place(&self, kind: Medium) -> Option<&Place> {
        match kind {
            Medium::Picture => self.pictures.as_ref().map(|p| &p.place),
            Medium::Sound => self.sounds.as_ref().map(|s| &s.place),
        }
    }

    /// Puts the vocabulary's tokens where a prompt's `ids` have those of
    /// `media`.
    pub fn name_tokens(&self, media: &Media, ids: &mut [u32]) {
        for p in &media.pieces {
            let kind = match p.kind {
                PieceKind::Picture { .. } => Medium::Picture,
                PieceKind::Sound => Medium::Sound,
            };
            let (Some(place), Some(run)) = (self.place(kind), ids.get_mut(p.at..p.end())) else {
                continue;
            };
            for t in run.iter_mut().filter(|t| is_media_token(**t)) {
                *t = place.soft;
            }
            if let (Some(close), Some(last)) = (place.close, run.last_mut()) {
                *last = close;
            }
        }
    }

    /// The picture or clip behind a link, cut for the model.
    pub fn show(&self, link: &Link) -> Result<Shown, String> {
        self.read(link.medium, &file(&link.url, self.fetches)?)
    }

    /// The picture or clip in a file, cut for the model.
    pub fn read(&self, kind: Medium, file: &[u8]) -> Result<Shown, String> {
        let key = keyed(file);
        match (kind, &self.pictures, &self.sounds) {
            (Medium::Picture, Some(p), _) => {
                let patches = p.reader.read(file).map_err(|e| e.to_string())?;
                let rows = patches.wide * patches.high;
                let (tokens, line) = match p.tokens {
                    Tokens::Squares(pool) => (rows / (pool * pool), 0),
                    Tokens::Lines(pool) => {
                        let line = patches.wide / pool + 1;
                        (line * (patches.high / pool), line)
                    }
                    Tokens::Always(n) => (n, 0),
                };
                Ok(Shown {
                    kind: PieceKind::Picture {
                        wide: patches.wide,
                        high: patches.high,
                    },
                    rows,
                    width: patches.values.len() / rows.max(1),
                    tokens,
                    line,
                    features: patches.values,
                    key,
                })
            }
            (Medium::Sound, _, Some(s)) => hear(s, file, key),
            (Medium::Picture, ..) => Err("this model reads no pictures".to_string()),
            (Medium::Sound, ..) => Err("this model reads no sound".to_string()),
        }
    }

    /// The tokens of a prompt whose text has the template's sign for each of
    /// `shown`, and the media they stand for.
    pub fn prompt<E: std::fmt::Display>(
        &self,
        text: &str,
        shown: &[Arc<Shown>],
        encode: impl Fn(&str) -> Result<Vec<u32>, E>,
    ) -> Result<(Vec<u32>, Option<Media>), String> {
        let encode = |text: &str| encode(text).map_err(|e| e.to_string());
        if shown.is_empty() {
            return Ok((encode(text)?, None));
        }
        let pictures = self.pictures.iter().map(|p| &p.place);
        let sounds = self.sounds.iter().map(|s| &s.place);
        let written = pictures.chain(sounds);
        let text = written.fold(text.to_string(), |text, p| text.replace(p.sign, p.written));
        let ids = encode(&text)?;
        let [picture, sound] =
            [Medium::Picture, Medium::Sound].map(|k| self.place(k).map(|p| p.soft));
        let stands = |id: u32| picture == Some(id) || sound == Some(id);
        let places = ids.iter().filter(|&&t| stands(t)).count();
        if places != shown.len() {
            return Err(format!(
                "{} pictures and clips, and the prompt has places for {places}",
                shown.len()
            ));
        }
        let more: usize = shown.iter().map(|p| p.tokens).sum();
        let mut all = Vec::with_capacity(ids.len() + more);
        let mut media = Media {
            whole_prompt: self.whole_prompt,
            splits: self.splits,
            places: self.places,
            ..Media::default()
        };
        let mut next = shown.iter();
        for id in ids {
            let Some(p) = stands(id).then(|| next.next()).flatten() else {
                all.push(id);
                continue;
            };
            if (p.kind == PieceKind::Sound) != (sound == Some(id)) {
                return Err("the template puts sound in a picture's place".to_string());
            }
            media.pieces.push(Piece {
                kind: p.kind,
                from: media.features.len(),
                rows: p.rows,
                width: p.width,
                at: all.len(),
                tokens: p.tokens,
                key: p.key,
            });
            media.features.extend_from_slice(&p.features);
            let ends = self.place(Medium::Picture).and_then(|p| p.ends);
            all.extend((0..p.tokens).map(|i| match ends {
                Some([_, last]) if i + 1 == p.tokens => last,
                Some([end, _]) if p.line > 0 && (i + 1) % p.line == 0 => end,
                _ => media_token(p.key, i),
            }));
        }
        Ok((all, Some(media)))
    }
}

/// How a Qwen wants pictures: its settings name the fewest and the most pixels
/// (as the squares of two edges, in the newer ones).
fn qwen_reader(c: &QwenEyeConfig, settings: Option<&str>) -> Result<PictureReader, String> {
    let said: Value = serde_json::from_str(settings.unwrap_or("{}")).map_err(|e| e.to_string())?;
    // transformers 5 keeps them under the processor's.
    let said = said.get("image_processor").unwrap_or(&said);
    let pixels = |edge: &str, name: &str, usual: usize| {
        let of = said["size"][edge].as_u64().or(said[name].as_u64());
        of.map_or(usual, |n| n as usize)
    };
    let three = |name: &str, usual: [f32; 3]| {
        let all = said[name].as_array().filter(|a| a.len() == 3);
        all.map_or(usual, |a| {
            std::array::from_fn(|i| a[i].as_f64().unwrap_or(0.5) as f32)
        })
    };
    let area = c.patch * c.patch;
    let most = pixels("longest_edge", "max_pixels", 16_777_216);
    let (usual, fewest) = match c.windows {
        None => ([[0.5; 3]; 2], 65_536),
        // CLIP's.
        Some(_) => (
            [
                [0.481_454_66, 0.457_827_5, 0.408_210_73],
                [0.268_629_54, 0.261_302_6, 0.275_777_1],
            ],
            3136,
        ),
    };
    Ok(PictureReader {
        size: Size::Area {
            least: pixels("shortest_edge", "min_pixels", fewest),
            most: most.min(attunellm_model::qwen_eye::MOST_PATCHES * area),
            step: c.patch * c.pool,
        },
        patch: c.patch,
        filter: Filter::Bicubic,
        mean: three("image_mean", usual[0]),
        std: three("image_std", usual[1]),
    })
}

/// A number the content of a file is known by while this process runs. Keyed
/// afresh in every one, so that no client can make a picture that takes
/// another's place in the prefix cache.
fn keyed(content: impl std::hash::Hash) -> u64 {
    static KEY: OnceLock<RandomState> = OnceLock::new();
    KEY.get_or_init(RandomState::new).hash_one(content)
}

/// The same for the samples of a clip.
pub(crate) fn content_key(samples: &[f32]) -> u64 {
    keyed(samples.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
}

/// The clip in a file, as the rows the model reads.
fn hear(s: &Sounds, file: &[u8], key: u64) -> Result<Shown, String> {
    let clip = attunellm_audio::decode(file).map_err(|e| e.to_string())?;
    let rate = match &s.form {
        SoundForm::Samples(_) => RATE,
        SoundForm::Mel(mel, _) => mel.rate,
        SoundForm::Windows(mel, _) => mel.rate,
    };
    let seconds = clip.seconds();
    let samples = attunellm_audio::resample(&clip.samples, clip.rate, rate);
    let (features, rows, width, heard) = match &s.form {
        SoundForm::Samples(n) => {
            let rows = samples.len().div_ceil(*n);
            let mut all = samples;
            all.resize(rows * n, 0.0);
            (all, rows, *n, rows)
        }
        SoundForm::Mel(mel, ear) => {
            let rows = mel.frames(samples.len());
            (mel.features(&samples), rows, mel.n_mels, ear.rows(rows))
        }
        SoundForm::Windows(mel, tokens) => {
            // Zeros up to whole windows, as for a transcription.
            let windows = samples.len().div_ceil(mel.window_samples);
            if windows > MOST_WINDOWS {
                return Err(format!(
                    "a clip of {seconds:.0} s: this model hears at most {} minutes at a time",
                    MOST_WINDOWS / 2
                ));
            }
            let mut all = samples;
            all.resize(windows * mel.window_samples, 0.0);
            let (features, frames) = match windows {
                0 => (Vec::new(), 0),
                _ => mel.features_whole(&all, 0, 1),
            };
            (features, frames, mel.n_mels, windows * tokens)
        }
    };
    if heard == 0 {
        return Err("a clip too short to hear".to_string());
    }
    // One of them is the token that closes the clip.
    let windows = matches!(s.form, SoundForm::Windows(..));
    if !windows && heard > s.always.map_or(MOST_SOUND, |n| n - 1) {
        return Err(format!(
            "a clip of {seconds:.1} s: this model hears at most 30 s at a time"
        ));
    }
    Ok(Shown {
        kind: PieceKind::Sound,
        features,
        rows,
        width,
        tokens: s.always.unwrap_or(heard),
        line: 0,
        key,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_keeps_its_place_in_a_text() {
        let (a, b) = (mark(Medium::Picture, 0), mark(Medium::Sound, 12));
        let said = format!("look {a} and {b}");
        assert_eq!(marked(&said), [0, 12]);
        assert_eq!(
            json!(parts(&said)),
            json!([{"type": "text", "text": "look "}, {"type": "image"},
                   {"type": "text", "text": " and "}, {"type": "audio"}])
        );
        assert!(has_marks(&said) && !has_marks("plain"));
        assert_eq!(unmarked(&said), "look p0 and s12");
        assert!(marked("none").is_empty());
    }

    #[test]
    fn base64_of_both_alphabets_is_read() {
        assert_eq!(from_base64("TWFu").unwrap(), b"Man");
        assert_eq!(from_base64("TWE=").unwrap(), b"Ma");
        assert_eq!(from_base64("TQ").unwrap(), b"M");
        assert_eq!(from_base64("-_+/").unwrap(), from_base64("+/-_").unwrap());
        assert_eq!(from_base64("T!").map(|_| ()), None);
        assert_eq!(from_base64("TWFuT"), None);
    }

    #[test]
    fn links_are_followed_only_where_allowed() {
        assert_eq!(file("data:image/png;base64,TWFu", false).unwrap(), b"Man");
        assert_eq!(file("data:TWFu", false).unwrap(), b"Man");
        assert!(file("data:image/svg+xml,<svg/>", false).is_err());
        assert!(file("file:///etc/passwd", true).is_err());
        let refused = file("http://localhost/a.png", false).unwrap_err();
        assert!(refused.contains("--fetch-media"), "{refused}");
    }
}
