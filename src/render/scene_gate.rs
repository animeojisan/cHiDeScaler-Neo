//! v1016: scene-cut gate for DirectML frame interpolation.
//!
//! Ports the NeoAMD Backend Pack v144 decision unchanged (NeoAMD keeps its own
//! copy inside the pack):
//! * exported gate: 64x36 half-pixel bilinear thumbnails, cut when
//!   mad > .17 && mean channel difference > .03 && correlation < .65;
//! * v138 structural rule, OR-ed: 64x36 thumbnails where each cell is the mean
//!   of an 8x8 grid of point samples, dark flat rows/columns (letterbox /
//!   pillarbox) excluded, "calm before" history of the last 12 pairs (needs 6),
//!   then mad > .13 && corr < .30 or mad > .18 && corr < .45.
//! On a cut the caller feeds the first picture as both model inputs, so every
//! phase shows the first picture (the NeoAMD behaviour) on every output route.
//! CHIDESCALER_DML_SCENE_GATE=0 disables it (v1015 behaviour).

pub const TW: usize = 64;
pub const TH: usize = 36;
const CELLS: usize = TW * TH;
const K: usize = 8;
const LOOK: usize = 12;
const WARM: usize = 6;

/// Two thumbnails of one picture, RGB interleaved, values in [0, 1].
#[derive(Clone)]
pub struct Thumbs {
    pub bil: Vec<f32>,
    pub boxt: Vec<f32>,
}

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("CHIDESCALER_DML_SCENE_GATE").ok().as_deref().map(str::trim),
            Some("0" | "off")
        );
        log::info!(
            "dml-scene-gate-policy: enabled={on} rule=neoamd-v144 exported(mad>.17 md>.03 corr<.65) structural-v138(calm<.25x look=12 t1 .13/.30 t2 .18/.45) cut=first-picture-both-inputs"
        );
        on
    })
}

/// CPU thumbnails from an RGBA8/RGB8 picture (same sampling as the pack).
pub fn thumbs_from_pixels(p: &[u8], w: usize, h: usize, stride: usize) -> Option<Thumbs> {
    if w == 0 || h == 0 || stride < 3 || p.len() < w * h * stride {
        return None;
    }
    let v = |x: usize, y: usize, c: usize| p[(y * w + x) * stride + c] as f32 / 255.0;
    let mut bil = vec![0f32; CELLS * 3];
    for y in 0..TH {
        let sy = (((y as f32 + 0.5) * h as f32 / TH as f32) - 0.5).clamp(0.0, h as f32 - 1.0);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let ay = sy - y0 as f32;
        for x in 0..TW {
            let sx = (((x as f32 + 0.5) * w as f32 / TW as f32) - 0.5).clamp(0.0, w as f32 - 1.0);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let ax = sx - x0 as f32;
            for c in 0..3 {
                let t0 = ax.mul_add(v(x1, y0, c) - v(x0, y0, c), v(x0, y0, c));
                let t1 = ax.mul_add(v(x1, y1, c) - v(x0, y1, c), v(x0, y1, c));
                bil[(y * TW + x) * 3 + c] = ay.mul_add(t1 - t0, t0);
            }
        }
    }
    let mut boxt = vec![0f32; CELLS * 3];
    let xs: Vec<usize> = (0..TW * K)
        .map(|i| ((((i as f64) + 0.5) * w as f64 / (TW * K) as f64) as usize).min(w - 1))
        .collect();
    for oy in 0..TH {
        let mut acc = [0f32; TW * 3];
        for ky in 0..K {
            let y = ((((oy * K + ky) as f64) + 0.5) * h as f64 / (TH * K) as f64) as usize;
            let y = y.min(h - 1);
            for ox in 0..TW {
                for kx in 0..K {
                    let q = (y * w + xs[ox * K + kx]) * stride;
                    for c in 0..3 {
                        acc[ox * 3 + c] += p[q + c] as f32 / 255.0;
                    }
                }
            }
        }
        for i in 0..TW * 3 {
            boxt[oy * TW * 3 + i] = acc[i] / (K * K) as f32;
        }
    }
    Some(Thumbs { bil, boxt })
}

/// Thumbnails of both pictures from the GL readback (see `GL_THUMBS_FRAG`):
/// a 128x72 RGBA float image, rows 0..36 picture A, 36..72 picture B,
/// columns 0..64 bilinear, 64..128 box.
pub fn thumbs_from_gl_readback(buf: &[f32]) -> Option<(Thumbs, Thumbs)> {
    if buf.len() < 128 * 72 * 4 {
        return None;
    }
    let take = |row0: usize, col0: usize| {
        let mut out = vec![0f32; CELLS * 3];
        for y in 0..TH {
            for x in 0..TW {
                let src = ((row0 + y) * 128 + col0 + x) * 4;
                out[(y * TW + x) * 3..(y * TW + x) * 3 + 3].copy_from_slice(&buf[src..src + 3]);
            }
        }
        out
    };
    Some((
        Thumbs {
            bil: take(0, 0),
            boxt: take(0, TW),
        },
        Thumbs {
            bil: take(TH, 0),
            boxt: take(TH, TW),
        },
    ))
}

/// One fragment per thumbnail cell; texelFetch reproduces the CPU sampling.
pub const GL_THUMBS_FRAG: &str = r#"#version 330
out vec4 frag; uniform sampler2D ta; uniform sampler2D tb;
vec3 px(sampler2D t, int x, int y){ return texelFetch(t, ivec2(x, y), 0).rgb; }
vec3 bil(sampler2D t, int x, int y){
  ivec2 s = textureSize(t, 0); float W = float(s.x), H = float(s.y);
  float sx = clamp((float(x) + 0.5) * W / 64.0 - 0.5, 0.0, W - 1.0);
  float sy = clamp((float(y) + 0.5) * H / 36.0 - 0.5, 0.0, H - 1.0);
  int x0 = int(floor(sx)), y0 = int(floor(sy)); int x1 = min(x0 + 1, s.x - 1), y1 = min(y0 + 1, s.y - 1);
  float ax = sx - float(x0), ay = sy - float(y0);
  vec3 t0 = mix(px(t, x0, y0), px(t, x1, y0), ax); vec3 t1 = mix(px(t, x0, y1), px(t, x1, y1), ax);
  return mix(t0, t1, ay); }
vec3 boxt(sampler2D t, int ox, int oy){
  ivec2 s = textureSize(t, 0); vec3 acc = vec3(0.0);
  for (int ky = 0; ky < 8; ++ky) {
    int y = min(int((float(oy * 8 + ky) + 0.5) * float(s.y) / 288.0), s.y - 1);
    for (int kx = 0; kx < 8; ++kx) {
      int x = min(int((float(ox * 8 + kx) + 0.5) * float(s.x) / 512.0), s.x - 1);
      acc += px(t, x, y); } }
  return acc / 64.0; }
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); bool second = p.y >= 36; int y = second ? p.y - 36 : p.y;
  bool isbox = p.x >= 64; int x = isbox ? p.x - 64 : p.x; vec3 v;
  if (second) v = isbox ? boxt(tb, x, y) : bil(tb, x, y); else v = isbox ? boxt(ta, x, y) : bil(ta, x, y);
  frag = vec4(v, 1.0); }
"#;

fn exported_cut(a: &[f32], b: &[f32]) -> (bool, f32, f32, f32) {
    let n = CELLS as f32;
    let (mut m0, mut m1, mut mad) = ([0f32; 3], [0f32; 3], 0f32);
    for i in 0..CELLS {
        for c in 0..3 {
            let (x, y) = (a[i * 3 + c], b[i * 3 + c]);
            m0[c] += x;
            m1[c] += y;
            mad += (x - y).abs();
        }
    }
    for c in 0..3 {
        m0[c] /= n;
        m1[c] /= n;
    }
    mad /= n * 3.0;
    let md = ((m0[0] - m1[0]).abs() + (m0[1] - m1[1]).abs() + (m0[2] - m1[2]).abs()) / 3.0;
    let (mut num, mut d0, mut d1) = (0f32, 0f32, 0f32);
    for i in 0..CELLS {
        for c in 0..3 {
            let (x, y) = (a[i * 3 + c] - m0[c], b[i * 3 + c] - m1[c]);
            num += x * y;
            d0 += x * x;
            d1 += y * y;
        }
    }
    let t = n * 3.0;
    let den = ((d0 / t) * (d1 / t)).sqrt();
    let corr = if den > 0.0 { (num / t) / den } else { f32::NAN };
    (mad > 0.17 && md > 0.03 && corr < 0.65, mad, md, corr)
}

/// Rows/columns dark and flat in both pictures are excluded (v138).
fn structural_stats(x: &[f32], y: &[f32]) -> (f32, f32) {
    const BLACK: f32 = 0.12;
    const FLAT: f32 = 0.03;
    let lum = |t: &[f32], r: usize, q: usize| {
        let v = &t[(r * TW + q) * 3..];
        (v[0] + v[1] + v[2]) / 3.0
    };
    let flat_row = |t: &[f32], r: usize| {
        let (mut s, mut mn, mut mx) = (0f32, 1e9f32, -1e9f32);
        for q in 0..TW {
            let l = lum(t, r, q);
            s += l;
            mn = mn.min(l);
            mx = mx.max(l);
        }
        s / (TW as f32) < BLACK && mx - mn < FLAT
    };
    let flat_col = |t: &[f32], q: usize| {
        let (mut s, mut mn, mut mx) = (0f32, 1e9f32, -1e9f32);
        for r in 0..TH {
            let l = lum(t, r, q);
            s += l;
            mn = mn.min(l);
            mx = mx.max(l);
        }
        s / (TH as f32) < BLACK && mx - mn < FLAT
    };
    let mut row_on = [true; TH];
    let mut col_on = [true; TW];
    let (mut nr, mut nc) = (0usize, 0usize);
    for r in 0..TH {
        row_on[r] = !(flat_row(x, r) && flat_row(y, r));
        nr += row_on[r] as usize;
    }
    for q in 0..TW {
        col_on[q] = !(flat_col(x, q) && flat_col(y, q));
        nc += col_on[q] as usize;
    }
    if nr < 12 || nc < 20 {
        row_on = [true; TH];
        col_on = [true; TW];
        nr = TH;
        nc = TW;
    }
    let n = (nr * nc) as f64;
    let (mut m0, mut m1, mut mad) = ([0f64; 3], [0f64; 3], 0f64);
    for r in (0..TH).filter(|&r| row_on[r]) {
        for q in (0..TW).filter(|&q| col_on[q]) {
            for k in 0..3 {
                let (a, b) = (
                    x[(r * TW + q) * 3 + k] as f64,
                    y[(r * TW + q) * 3 + k] as f64,
                );
                m0[k] += a;
                m1[k] += b;
                mad += (a - b).abs();
            }
        }
    }
    for k in 0..3 {
        m0[k] /= n;
        m1[k] /= n;
    }
    let (mut num, mut d0, mut d1) = (0f64, 0f64, 0f64);
    for r in (0..TH).filter(|&r| row_on[r]) {
        for q in (0..TW).filter(|&q| col_on[q]) {
            for k in 0..3 {
                let a = x[(r * TW + q) * 3 + k] as f64 - m0[k];
                let b = y[(r * TW + q) * 3 + k] as f64 - m1[k];
                num += a * b;
                d0 += a * a;
                d1 += b * b;
            }
        }
    }
    let den = (d0 * d1).sqrt();
    (
        (mad / (n * 3.0)) as f32,
        if den > 0.0 {
            (num / den) as f32
        } else {
            f32::NAN
        },
    )
}

/// Per-stream decision state (the structural rule's calm history).
#[derive(Default)]
pub struct SceneGate {
    hist: [f32; LOOK],
    n: usize,
    pos: usize,
    pub pairs: u64,
    pub cuts: u64,
}

impl SceneGate {
    /// Decide one source pair (call exactly once per pair, like the pack).
    pub fn decide(&mut self, a: &Thumbs, b: &Thumbs) -> bool {
        let (exported, mad, md, corr) = exported_cut(&a.bil, &b.bil);
        let (smad, scorr) = structural_stats(&a.boxt, &b.boxt);
        let prev = self.hist[..self.n].iter().copied().fold(0f32, f32::max);
        let calm = self.n >= WARM && prev < 0.25 * smad;
        let structural = calm && ((smad > 0.13 && scorr < 0.30) || (smad > 0.18 && scorr < 0.45));
        self.hist[self.pos] = smad;
        self.pos = (self.pos + 1) % LOOK;
        self.n = (self.n + 1).min(LOOK);
        self.pairs += 1;
        let cut = exported || structural;
        if cut {
            self.cuts += 1;
            if self.cuts <= 8 || self.cuts % 100 == 0 {
                log::info!(
                    "dml-scene-cut: pair={} cuts={} exported={} structural={} mad={:.3} md={:.3} corr={:.3} smad={:.3} scorr={:.3} action=first-picture-both-inputs",
                    self.pairs,
                    self.cuts,
                    exported,
                    structural,
                    mad,
                    md,
                    corr,
                    smad,
                    scorr
                );
            }
        }
        cut
    }
}
