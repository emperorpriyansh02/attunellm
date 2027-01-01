//! MobileNetV5, how Gemma 3n sees: a network of convolutions over a square
//! picture, in stages that halve its sides and add channels. Three kinds of
//! block: a convolution and a matrix back (the first stage); channels widened
//! by a matrix, each convolved by itself, and narrowed by another; and
//! attention of every place to every place, or to every other one each way,
//! whose heads share one key and one value. At the end the last two stages'
//! places are read together, and squares of them become a token.
//!
//! A place's channels stand together (the rows of a matmul). The network's
//! shape is read from its weights.

use std::collections::HashMap;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, Conv2d, DeviceBuffer, Dtype, PagedAttention,
    Precision, WeightSource, attention_tiles,
};
use attunellm_quant::DequantRegistry;

use crate::audio_encoder::{PAGE, fit, scratch};
use crate::conv2d::{UNFOLDED, Unfold, channels_last, slices};
use crate::error::ModelError;
use crate::siglip::by_squares;
use crate::weights::tensor;

/// Of every norm.
const EPS: f32 = 1e-6;
/// The colours of a pixel.
const COLOURS: usize = 3;

/// A convolution of each channel by itself, and the norm after it.
#[derive(Clone, Debug)]
pub struct Depthwise<T> {
    /// [channels][kernel · kernel].
    pub taps: T,
    pub norm: T,
    pub kernel: usize,
    pub stride: usize,
}

/// Attention whose heads share a key and a value.
#[derive(Clone, Debug)]
pub struct MultiQuery<T> {
    pub norm: T,
    pub q: T,
    pub k: T,
    pub v: T,
    /// What makes every other place each way, for the keys and the values.
    pub fewer: Option<[Depthwise<T>; 2]>,
    pub out: T,
    /// What each channel is multiplied by.
    pub scale: T,
    pub heads: usize,
    pub dim: usize,
    /// Which of the network's shapes of attention it has.
    look: usize,
}

/// A block of the network (`T`: host vectors or device buffers).
#[derive(Clone, Debug)]
pub enum Block<T> {
    Edge {
        /// [mid][kernel · kernel · from].
        conv: T,
        down: T,
        norms: [T; 2],
        kernel: usize,
        stride: usize,
        mid: usize,
        to: usize,
    },
    Inverted {
        start: Option<Depthwise<T>>,
        up: T,
        up_norm: T,
        middle: Option<Depthwise<T>>,
        down: T,
        /// With what each channel is multiplied by after it.
        down_norm: T,
        mid: usize,
        to: usize,
    },
    Attention(Box<MultiQuery<T>>),
}

/// Places on a side, and the channels of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grid {
    side: usize,
    channels: usize,
}

impl Grid {
    fn places(self) -> usize {
        self.side * self.side
    }

    fn values(self) -> usize {
        self.places() * self.channels
    }

    /// What a convolution with an output for every `stride` places makes of
    /// them.
    fn conv(self, kernel: usize, stride: usize) -> Conv2d {
        let Self { side, channels } = self;
        Conv2d {
            rows: side,
            cols: side,
            channels,
            kernel,
            stride,
            pad: [[0; 2]; 2],
        }
        .same()
    }

    fn by(self, stride: usize, channels: usize) -> Self {
        Self {
            side: self.side.div_ceil(stride.max(1)),
            channels,
        }
    }
}

impl<T> Depthwise<T> {
    fn map<U>(
        &self,
        f: &mut impl FnMut(&T, bool) -> Result<U, ModelError>,
    ) -> Result<Depthwise<U>, ModelError> {
        Ok(Depthwise {
            taps: f(&self.taps, false)?,
            norm: f(&self.norm, false)?,
            kernel: self.kernel,
            stride: self.stride,
        })
    }
}

impl<T> Block<T> {
    /// The places it leaves of `g`.
    fn after(&self, g: Grid) -> Grid {
        match self {
            Self::Edge { stride, to, .. } => g.by(*stride, *to),
            Self::Inverted {
                start, middle, to, ..
            } => {
                let strides = [start, middle].map(|d| d.as_ref().map_or(1, |d| d.stride));
                g.by(strides[0], g.channels).by(strides[1], *to)
            }
            Self::Attention(_) => g,
        }
    }

    /// Every tensor through `f`, which is told whether it is a matrix.
    fn map<U>(
        &self,
        f: &mut impl FnMut(&T, bool) -> Result<U, ModelError>,
    ) -> Result<Block<U>, ModelError> {
        let depthwise = |d: &Option<Depthwise<T>>, f: &mut _| d.as_ref().map(|d| d.map(f));
        Ok(match self {
            Self::Edge {
                conv,
                down,
                norms: [n0, n1],
                kernel,
                stride,
                mid,
                to,
            } => Block::Edge {
                conv: f(conv, true)?,
                down: f(down, true)?,
                norms: [f(n0, false)?, f(n1, false)?],
                kernel: *kernel,
                stride: *stride,
                mid: *mid,
                to: *to,
            },
            Self::Inverted {
                start,
                up,
                up_norm,
                middle,
                down,
                down_norm,
                mid,
                to,
            } => Block::Inverted {
                start: depthwise(start, f).transpose()?,
                up: f(up, true)?,
                up_norm: f(up_norm, false)?,
                middle: depthwise(middle, f).transpose()?,
                down: f(down, true)?,
                down_norm: f(down_norm, false)?,
                mid: *mid,
                to: *to,
            },
            Self::Attention(a) => Block::Attention(Box::new(MultiQuery {
                norm: f(&a.norm, false)?,
                q: f(&a.q, true)?,
                k: f(&a.k, true)?,
                v: f(&a.v, true)?,
                fewer: match &a.fewer {
                    Some([k, v]) => Some([k.map(f)?, v.map(f)?]),
                    None => None,
                },
                out: f(&a.out, true)?,
                scale: f(&a.scale, false)?,
                heads: a.heads,
                dim: a.dim,
                look: a.look,
            })),
        })
    }
}

/// The network's weights.
#[derive(Clone, Debug)]
pub struct MobileNetWeights<T> {
    /// The first convolution, its bias and its norm.
    pub stem: [T; 3],
    pub stem_channels: usize,
    pub stages: Vec<Vec<Block<T>>>,
    /// The matrix that widens the last two stages' places, by the channels of
    /// each: [mid][its channels].
    pub fuse: [T; 2],
    pub fuse_norm: T,
    /// [out][mid], its norm, and that of the tokens.
    pub out: T,
    pub out_norm: T,
    pub last: T,
    pub mid: usize,
    /// Channels of a token.
    pub hidden: usize,
}

/// The tensors of a model under a name.
struct Under<'a> {
    source: &'a dyn WeightSource,
    registry: &'a DequantRegistry,
    prefix: &'a str,
    shapes: HashMap<&'a str, &'a [usize]>,
}

impl<'a> Under<'a> {
    fn new(source: &'a dyn WeightSource, registry: &'a DequantRegistry, prefix: &'a str) -> Self {
        let named = source
            .tensors()
            .iter()
            .filter_map(|t| Some((t.name.strip_prefix(prefix)?, t.shape.as_slice())));
        Self {
            source,
            registry,
            prefix,
            shapes: named.collect(),
        }
    }

    fn has(&self, name: &str) -> bool {
        self.shapes.contains_key(name)
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        let name = format!("{}{name}", self.prefix);
        tensor(self.source, self.registry, &name, shape)
    }

    /// The first two sizes of a tensor of four, and its taps.
    fn conv(&self, name: &str) -> Result<[usize; 3], ModelError> {
        match self.shapes.get(name) {
            Some(&&[to, from, kernel, across]) if kernel == across => Ok([to, from, kernel]),
            other => Err(ModelError::Unsupported(format!(
                "{}{name} of {other:?}",
                self.prefix
            ))),
        }
    }

    /// A matrix between the channels of a place, from `from` of them.
    fn matrix(&self, name: &str, from: usize) -> Result<(Vec<f32>, usize), ModelError> {
        let [to, _, _] = self.conv(name)?;
        Ok((self.get(name, &[to, from, 1, 1])?, to))
    }

    /// The depthwise convolution `{at}{conv}`, if there, and its norm.
    fn depthwise(
        &self,
        [conv, norm]: [String; 2],
        channels: usize,
        stride: usize,
    ) -> Result<Option<Depthwise<Vec<f32>>>, ModelError> {
        if !self.has(&conv) {
            return Ok(None);
        }
        let [_, _, kernel] = self.conv(&conv)?;
        Ok(Some(Depthwise {
            taps: self.get(&conv, &[channels, 1, kernel, kernel])?,
            norm: self.get(&norm, &[channels])?,
            kernel,
            stride,
        }))
    }

    /// Block `i` of a stage, at `p`, for places of `from` channels; None if
    /// there is none.
    fn block(&self, p: &str, i: usize, from: usize) -> Result<Option<Block<Vec<f32>>>, ModelError> {
        // A stage's first block leaves every other place each way.
        let stride = if i == 0 { 2 } else { 1 };
        let name = |part: &str| format!("{p}{part}.weight");
        if self.has(&name("conv_exp")) {
            let [mid, _, kernel] = self.conv(&name("conv_exp"))?;
            let conv = self.get(&name("conv_exp"), &[mid, from, kernel, kernel])?;
            let (down, to) = self.matrix(&name("conv_pwl"), mid)?;
            let block = Block::Edge {
                conv: channels_last(&conv, from, kernel),
                down,
                norms: [
                    self.get(&name("bn1"), &[mid])?,
                    self.get(&name("bn2"), &[to])?,
                ],
                kernel,
                stride,
                mid,
                to,
            };
            return Ok(Some(block));
        }
        let scale = format!("{p}layer_scale.gamma");
        let depthwise = |part: &str, [conv, norm]: [&str; 2], channels, stride| {
            let names = [conv, norm].map(|n| name(&format!("{part}.{n}")));
            self.depthwise(names, channels, stride)
        };
        if self.has(&name("pw_exp.conv")) {
            let (up, mid) = self.matrix(&name("pw_exp.conv"), from)?;
            let (down, to) = self.matrix(&name("pw_proj.conv"), mid)?;
            let parts = ["conv", "bn"];
            let middle = depthwise("dw_mid", parts, mid, stride)?;
            let first = if middle.is_some() { 1 } else { stride };
            let start = depthwise("dw_start", parts, from, first)?;
            if stride > 1 && start.is_none() && middle.is_none() {
                return Err(ModelError::Unsupported(format!(
                    "{p}: a stage that starts without a convolution"
                )));
            }
            let norm = self.get(&name("pw_proj.bn"), &[to])?;
            let scale = self.get(&scale, &[to])?;
            let block = Block::Inverted {
                start,
                up,
                up_norm: self.get(&name("pw_exp.bn"), &[mid])?,
                middle,
                down,
                down_norm: norm.iter().zip(&scale).map(|(n, s)| n * s).collect(),
                mid,
                to,
            };
            return Ok(Some(block));
        }
        if !self.has(&name("attn.query.proj")) {
            return Ok(None);
        }
        let (q, queries) = self.matrix(&name("attn.query.proj"), from)?;
        let (k, dim) = self.matrix(&name("attn.key.proj"), from)?;
        let (v, values) = self.matrix(&name("attn.value.proj"), from)?;
        let heads = queries / dim.max(1);
        if values != dim || heads * dim != queries || stride > 1 {
            return Err(ModelError::Unsupported(format!(
                "{p}: queries of {queries}, keys of {dim} and values of {values}"
            )));
        }
        let parts = ["down_conv", "norm"];
        let fewer = (
            depthwise("attn.key", parts, from, 2)?,
            depthwise("attn.value", parts, from, 2)?,
        );
        let out = self.get(&name("attn.output.proj"), &[from, queries, 1, 1])?;
        let block = Block::Attention(Box::new(MultiQuery {
            norm: self.get(&name("norm"), &[from])?,
            q,
            k,
            v,
            fewer: match fewer {
                (Some(k), Some(v)) => Some([k, v]),
                (None, None) => None,
                _ => {
                    return Err(ModelError::Unsupported(format!(
                        "{p}: keys and values of different places"
                    )));
                }
            },
            out,
            scale: self.get(&scale, &[from])?,
            heads,
            dim,
            look: 0,
        }));
        Ok(Some(block))
    }
}

impl MobileNetWeights<Vec<f32>> {
    /// Under `prefix` (`model.vision_tower.timm_model.`), with `hidden`
    /// channels for a token.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        prefix: &str,
        hidden: usize,
    ) -> Result<Self, ModelError> {
        let u = Under::new(source, registry, prefix);
        let name = "conv_stem.conv.weight";
        let [stem_channels, _, taps] = u.conv(name)?;
        let conv = u.get(name, &[stem_channels, COLOURS, 3, 3])?;
        let stem = [
            channels_last(&conv, COLOURS, taps),
            u.get("conv_stem.conv.bias", &[stem_channels])?,
            u.get("conv_stem.bn.weight", &[stem_channels])?,
        ];
        let (mut stages, mut ends) = (Vec::new(), Vec::new());
        let mut channels = stem_channels;
        loop {
            let (s, mut stage) = (stages.len(), Vec::new());
            while let Some(block) = {
                let i = stage.len();
                u.block(&format!("blocks.{s}.{i}."), i, channels)?
            } {
                channels = block.after(Grid { side: 1, channels }).channels;
                stage.push(block);
            }
            if stage.is_empty() {
                break;
            }
            stages.push(stage);
            ends.push(channels);
        }
        let Some(&[high, low]) = ends.last_chunk() else {
            return Err(ModelError::Unsupported(format!(
                "a vision network of {} stages",
                stages.len()
            )));
        };
        let (both, mid) = u.matrix("msfa.ffn.pw_exp.conv.weight", high + low)?;
        let rows = || both.chunks_exact(high + low);
        Ok(Self {
            stem,
            stem_channels,
            stages,
            fuse: [
                rows().flat_map(|r| &r[..high]).copied().collect(),
                rows().flat_map(|r| &r[high..]).copied().collect(),
            ],
            fuse_norm: u.get("msfa.ffn.pw_exp.bn.weight", &[mid])?,
            out: u.get("msfa.ffn.pw_proj.conv.weight", &[hidden, mid, 1, 1])?,
            out_norm: u.get("msfa.ffn.pw_proj.bn.weight", &[hidden])?,
            last: u.get("msfa.norm.weight", &[hidden])?,
            mid,
            hidden,
        })
    }

    /// How many values they are.
    pub fn values(&self) -> usize {
        let mut all = 0;
        let counted = self.map(&mut |t: &Vec<f32>, _| {
            all += t.len();
            Ok(())
        });
        debug_assert!(counted.is_ok());
        all
    }
}

impl<T> MobileNetWeights<T> {
    /// Every tensor through `f`, which is told whether it is a matrix.
    fn map<U>(
        &self,
        f: &mut impl FnMut(&T, bool) -> Result<U, ModelError>,
    ) -> Result<MobileNetWeights<U>, ModelError> {
        let [conv, bias, norm] = &self.stem;
        let stem = [f(conv, true)?, f(bias, false)?, f(norm, false)?];
        let stages = (self.stages.iter())
            .map(|s| s.iter().map(|block| block.map(f)).collect())
            .collect::<Result<_, _>>()?;
        Ok(MobileNetWeights {
            stem,
            stem_channels: self.stem_channels,
            stages,
            fuse: [f(&self.fuse[0], true)?, f(&self.fuse[1], true)?],
            fuse_norm: f(&self.fuse_norm, false)?,
            out: f(&self.out, true)?,
            out_norm: f(&self.out_norm, false)?,
            last: f(&self.last, false)?,
            mid: self.mid,
            hidden: self.hidden,
        })
    }
}

/// Attention of `queries` places to `keys` of them, with its indices, which
/// are the same for every picture, and its scratch.
struct Look<B: Backend> {
    attn: PagedAttention,
    keys: usize,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    att: B::Buffer,
    caches: [B::Buffer; 2],
    scores: B::Buffer,
    slots: B::Indices,
    table: B::Indices,
    lens: B::Indices,
    tiles: B::Indices,
}

impl<B: Backend> Look<B> {
    fn new(
        b: &B,
        [queries, keys]: [usize; 2],
        [heads, dim]: [usize; 2],
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let kv_dtype = match precision.kv_cache {
            Dtype::F32 => Dtype::F32,
            _ => Dtype::F16,
        };
        let pages = keys.div_ceil(PAGE);
        let shape = PagedAttention {
            n_heads: heads,
            n_kv_heads: 1,
            head_dim: dim,
            page_size: PAGE,
            max_pages: pages,
            kernel: AttentionKernel::Reference,
            kv_dtype,
            rules: Default::default(),
        };
        let wanted = AttentionPlan::default_for(&b.attention_kernels(), &shape).prefill;
        let room = scratch([heads, 1], dim, PAGE, pages, queries);
        let attn = fit(shape, wanted, queries, room)?;
        let mut tiles = Vec::new();
        attention_tiles([queries], attn.tile_rows(), &mut tiles);
        let indices = |values: &[u32], limit: usize| {
            let mut out = b.alloc_indices(values.len())?;
            b.write_indices(values, limit as u32, &mut out)?;
            Ok::<_, ModelError>(out)
        };
        let all = |n: usize| (0..n as u32).collect::<Vec<u32>>();
        let wide = queries * heads * dim;
        let cache = || b.alloc_as(pages * PAGE * dim, kv_dtype);
        Ok(Self {
            attn,
            keys,
            q: b.alloc(wide)?,
            k: b.alloc(keys * dim)?,
            v: b.alloc(keys * dim)?,
            att: b.alloc(wide)?,
            caches: [cache()?, cache()?],
            scores: b.alloc(room)?,
            slots: indices(&all(keys), pages * PAGE)?,
            table: indices(&all(pages).repeat(queries), pages)?,
            lens: indices(&vec![keys as u32; queries], pages * PAGE + 1)?,
            tiles: indices(&tiles, queries + 1)?,
        })
    }

    /// What the queries in `q` read of the keys and values in `k` and `v`,
    /// into `att`.
    fn run(&mut self, b: &B) -> Result<(), ModelError> {
        let [k_cache, v_cache] = &mut self.caches;
        let a = &self.attn;
        let (k, v) = (&self.k, &self.v);
        b.write_kv(k, v, a.head_dim, &self.slots, k_cache, v_cache, a.kv_dtype)?;
        b.paged_attention(
            &self.q,
            k_cache,
            v_cache,
            a,
            &self.table,
            &self.lens,
            &self.tiles,
            &mut self.scores,
            &mut self.att,
        )?;
        Ok(())
    }
}

/// What the blocks work in: a picture's places in `h`, `x` and `y`, wider ones
/// in `wide` and `tall`.
struct Work<B: Backend> {
    unfold: Unfold<B>,
    h: B::Buffer,
    x: B::Buffer,
    y: B::Buffer,
    wide: B::Buffer,
    tall: B::Buffer,
    /// Zeros, for convolutions without a bias.
    none: B::Buffer,
}

/// The network on a backend, a picture at a time.
pub struct MobileNet<B: Backend> {
    w: MobileNetWeights<B::Buffer>,
    /// Pixels and tokens on a picture's side.
    side: usize,
    tokens: usize,
    looks: Vec<Look<B>>,
    work: Work<B>,
    /// The places of the stage before the last.
    high: B::Buffer,
    /// For each of them, the last stage's nearest.
    nearest: B::Indices,
    /// Them, by the squares that become a token.
    squares: B::Indices,
}

impl<B: Backend> MobileNet<B> {
    /// For pictures of `side` pixels a side, which become `tokens` tokens a
    /// side.
    pub fn new(
        b: &B,
        w: &MobileNetWeights<Vec<f32>>,
        side: usize,
        tokens: usize,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let mut w = w.map(&mut |t: &Vec<f32>, matrix| {
            Ok(match matrix {
                true => b.upload_as(t, precision.weights)?,
                false => b.upload(t)?,
            })
        })?;
        // What every step needs.
        let picture = Grid {
            side,
            channels: COLOURS,
        };
        let mut convs = vec![picture.conv(3, 2)];
        let mut g = picture.by(2, w.stem_channels);
        let (mut room, mut channels) = (picture.values().max(g.values()), g.channels);
        let mut wide = sliced(convs[0], g.channels);
        let (mut shapes, mut looks) = (Vec::new(), Vec::new());
        let mut ends = Vec::new();
        for stage in &mut w.stages {
            for block in stage {
                let after = block.after(g);
                match block {
                    Block::Edge {
                        kernel,
                        stride,
                        mid,
                        ..
                    } => {
                        let conv = g.conv(*kernel, *stride);
                        wide = wide.max(sliced(conv, (*mid).max(after.channels)));
                        convs.push(conv);
                    }
                    Block::Inverted { start, mid, .. } => {
                        let stride = start.as_ref().map_or(1, |d| d.stride);
                        wide = wide.max(g.by(stride, *mid).values());
                        channels = channels.max(*mid);
                    }
                    Block::Attention(a) => {
                        wide = wide.max(g.values());
                        let keys = g.by(1 + usize::from(a.fewer.is_some()), 1).places();
                        let shape = ([g.places(), keys], [a.heads, a.dim]);
                        a.look = match shapes.iter().position(|s| *s == shape) {
                            Some(k) => k,
                            None => {
                                looks.push(Look::new(b, shape.0, shape.1, precision)?);
                                shapes.push(shape);
                                shapes.len() - 1
                            }
                        };
                    }
                }
                g = after;
                room = room.max(g.values());
                channels = channels.max(g.channels);
            }
            ends.push(g);
        }
        let Some(&[high, low]) = ends.last_chunk() else {
            return Err(ModelError::Config("a network of one stage".to_string()));
        };
        if tokens == 0 || !high.side.is_multiple_of(tokens) {
            return Err(ModelError::Unsupported(format!(
                "pictures of {side} pixels for {tokens} tokens a side"
            )));
        }
        let pool = high.side / tokens;
        let room = room.max(high.places() * w.hidden);
        let wide = wide.max(high.places() * w.mid);
        let near = |i: usize| (i * low.side / high.side) as u32;
        let nearest = (0..high.places())
            .map(|i| near(i / high.side) * low.side as u32 + near(i % high.side))
            .collect::<Vec<u32>>();
        let mut indices = [
            b.alloc_indices(high.places())?,
            b.alloc_indices(high.places())?,
        ];
        b.write_indices(&nearest, low.places() as u32, &mut indices[0])?;
        let order = by_squares(high.side, high.side, pool);
        b.write_indices(&order, high.places() as u32, &mut indices[1])?;
        let [nearest, squares] = indices;
        Ok(Self {
            side,
            tokens,
            looks,
            work: Work {
                unfold: Unfold::new(b, convs)?,
                h: b.alloc(room)?,
                x: b.alloc(room)?,
                y: b.alloc(room)?,
                wide: b.alloc(wide)?,
                tall: b.alloc(wide)?,
                none: b.upload(&vec![0.0; channels])?,
            },
            high: b.alloc(high.values())?,
            nearest,
            squares,
            w,
        })
    }

    /// The tokens of a picture, [tokens · tokens][hidden], from its pixels row
    /// by row, each one's colours together, from 0 to 1.
    pub fn see(&mut self, b: &B, pixels: &[f32]) -> Result<&mut B::Buffer, ModelError> {
        let (w, t) = (&self.w, &mut self.work);
        let picture = Grid {
            side: self.side,
            channels: COLOURS,
        };
        if pixels.len() != picture.values() {
            return Err(ModelError::Batch(format!(
                "{} values for a picture of {} pixels a side",
                pixels.len(),
                self.side
            )));
        }
        b.write(pixels, &mut t.h)?;
        let mut g = picture.by(2, w.stem_channels);
        let [conv, bias, norm] = &w.stem;
        for s in slices(picture.conv(3, 2), UNFOLDED) {
            let n = t.convolve(b, &s, g, [conv, norm], Some(bias))?;
            let row = g.side * g.channels;
            b.copy(&t.tall, 0, &mut t.x, s.first * row, n * g.channels)?;
        }
        std::mem::swap(&mut t.h, &mut t.x);
        let before_last = w.stages.len() - 2;
        let mut high = g;
        for (i, stage) in w.stages.iter().enumerate() {
            for block in stage {
                t.run(b, block, g, &mut self.looks)?;
                g = block.after(g);
            }
            if i == before_last {
                high = g;
                b.copy(&t.h, 0, &mut self.high, 0, g.values())?;
            }
        }
        // Both stages' places, widened together.
        let (n, mid, hidden) = (high.places(), w.mid, w.hidden);
        b.matmul(&w.fuse[1], &t.h, g.places(), g.channels, &mut t.wide)?;
        b.gather_rows(&t.wide, mid, &self.nearest, &mut t.tall)?;
        b.matmul(&w.fuse[0], &self.high, n, high.channels, &mut t.wide)?;
        b.add_in_place(&mut t.wide, &t.tall, n * mid)?;
        b.rms_norm(&t.wide, &w.fuse_norm, EPS, n, &mut t.tall)?;
        b.gelu(&mut t.tall, n * mid, true)?;
        b.matmul(&w.out, &t.tall, n, mid, &mut t.x)?;
        b.rms_norm(&t.x, &w.out_norm, EPS, n, &mut t.y)?;
        // The mean of each square, normed.
        let tokens = self.tokens * self.tokens;
        b.gather_rows(&t.y, hidden, &self.squares, &mut t.x)?;
        b.mean_rows(&t.x, hidden, n / tokens, tokens, &mut t.y)?;
        b.rms_norm(&t.y, &w.last, EPS, tokens, &mut t.x)?;
        Ok(&mut t.x)
    }
}

/// The most values a slice of `conv` makes, of `channels` each place.
fn sliced(conv: Conv2d, channels: usize) -> usize {
    let (_, cols) = conv.out_shape().unwrap_or((0, 0));
    let rows = slices(conv, UNFOLDED).iter().map(|s| s.rows).max();
    rows.unwrap_or(0) * cols * channels
}

impl<B: Backend> Work<B> {
    /// Slice `s` of a convolution over `h`, normed and bent, in `tall`: places
    /// of `to`. Returns how many.
    fn convolve(
        &mut self,
        b: &B,
        s: &crate::conv2d::Slice,
        to: Grid,
        [conv, norm]: [&B::Buffer; 2],
        bias: Option<&B::Buffer>,
    ) -> Result<usize, ModelError> {
        let n = s.rows * to.side;
        let read = self.unfold.run(b, &self.h, s)?;
        b.matmul(conv, read, n, s.conv.width(), &mut self.wide)?;
        if let Some(bias) = bias {
            b.bias_add(&mut self.wide, bias, n)?;
        }
        b.rms_norm(&self.wide, norm, EPS, n, &mut self.tall)?;
        b.gelu(&mut self.tall, n * to.channels, true)?;
        Ok(n)
    }

    /// One block over the places `g` in `h`, which its own take the place of.
    fn run(
        &mut self,
        b: &B,
        block: &Block<B::Buffer>,
        g: Grid,
        looks: &mut [Look<B>],
    ) -> Result<(), ModelError> {
        let after = block.after(g);
        match block {
            Block::Edge {
                conv,
                down,
                norms: [n0, n1],
                kernel,
                stride,
                mid,
                to,
            } => {
                let wide = g.by(*stride, *mid);
                for s in slices(g.conv(*kernel, *stride), UNFOLDED) {
                    let n = self.convolve(b, &s, wide, [conv, n0], None)?;
                    b.matmul(down, &self.tall, n, *mid, &mut self.wide)?;
                    b.rms_norm(&self.wide, n1, EPS, n, &mut self.tall)?;
                    let at = s.first * wide.side * to;
                    b.copy(&self.tall, 0, &mut self.x, at, n * to)?;
                }
                if g == after {
                    b.add_in_place(&mut self.x, &self.h, g.values())?;
                }
                std::mem::swap(&mut self.h, &mut self.x);
            }
            Block::Inverted {
                start,
                up,
                up_norm,
                middle,
                down,
                down_norm,
                mid,
                ..
            } => {
                let none = &self.none;
                let mut at = g;
                let x = match start {
                    Some(d) => {
                        let conv = at.conv(d.kernel, d.stride);
                        b.depthwise_conv2d(&self.h, &d.taps, none, conv, 1, &mut self.x)?;
                        at = at.by(d.stride, at.channels);
                        b.rms_norm(&self.x, &d.norm, EPS, at.places(), &mut self.y)?;
                        &self.y
                    }
                    None => &self.h,
                };
                b.matmul(up, x, at.places(), at.channels, &mut self.wide)?;
                at.channels = *mid;
                b.rms_norm(&self.wide, up_norm, EPS, at.places(), &mut self.tall)?;
                b.gelu(&mut self.tall, at.values(), true)?;
                if let Some(d) = middle {
                    let conv = at.conv(d.kernel, d.stride);
                    b.depthwise_conv2d(&self.tall, &d.taps, none, conv, 1, &mut self.wide)?;
                    at = at.by(d.stride, at.channels);
                    b.rms_norm(&self.wide, &d.norm, EPS, at.places(), &mut self.tall)?;
                    b.gelu(&mut self.tall, at.values(), true)?;
                }
                b.matmul(down, &self.tall, at.places(), *mid, &mut self.x)?;
                b.rms_norm(&self.x, down_norm, EPS, at.places(), &mut self.y)?;
                match g == after {
                    true => b.add_in_place(&mut self.h, &self.y, g.values())?,
                    false => std::mem::swap(&mut self.h, &mut self.y),
                }
            }
            Block::Attention(a) => {
                let look = &mut looks[a.look];
                let (n, d) = (g.places(), g.channels);
                b.rms_norm(&self.h, &a.norm, EPS, n, &mut self.x)?;
                b.matmul(&a.q, &self.x, n, d, &mut look.q)?;
                for (i, w) in [&a.k, &a.v].into_iter().enumerate() {
                    let out = if i == 0 { &mut look.k } else { &mut look.v };
                    let Some(fewer) = &a.fewer else {
                        b.matmul(w, &self.x, n, d, out)?;
                        continue;
                    };
                    let c = &fewer[i];
                    let conv = g.conv(c.kernel, c.stride);
                    b.depthwise_conv2d(&self.x, &c.taps, &self.none, conv, 1, &mut self.wide)?;
                    b.rms_norm(&self.wide, &c.norm, EPS, look.keys, &mut self.tall)?;
                    b.matmul(w, &self.tall, look.keys, d, out)?;
                }
                look.run(b)?;
                b.matmul(&a.out, &look.att, n, a.heads * a.dim, &mut self.y)?;
                b.scale_columns(&mut self.y, &a.scale, n)?;
                b.add_in_place(&mut self.h, &self.y, g.values())?;
            }
        }
        Ok(())
    }
}

impl<B: Backend> MobileNet<B> {
    /// Values of the scratch it holds.
    pub fn scratch_values(&self) -> usize {
        let t = &self.work;
        [&t.h, &t.x, &t.y, &t.wide, &t.tall, &self.high]
            .iter()
            .map(|b| b.len())
            .sum()
    }
}
