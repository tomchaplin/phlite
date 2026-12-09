#![feature(alloc_error_hook)]
//! phlite compiled to WebAssembly for the browser playground.
//!
//! The pipelines, each taking plain arrays and an [`Options`] object and returning a [`Barcode`]:
//!
//! * [`rips`]: Vietoris–Rips persistence of a point cloud (any dimension) or a distance matrix, optionally DTM-weighted,
//!   by `phlite_clouds`;
//! * [`delaunay`]: alpha or Delaunay–Čech persistence of points in the plane or in space, by `phlite_clouds`;
//! * [`grpph`]: (grounded) persistent path homology of a weighted digraph, by `phlite_networks`;
//! * [`network`]: directed flag, ordered-tuple and Dowker complexes of a weighted digraph, by `phlite_networks`;
//! * [`image`]: persistence of a greyscale image (its cubical complex, T- or V-construction, sublevel or superlevel
//!   sets), by `phlite_images`;
//! * [`complex`]: persistence of an explicit filtered chain complex over Z/2, Z/3, Z/5 or Z/7, by `phlite_complexes`.
//!
//! With the `threads` feature (the default), the parallel algorithm runs on the global rayon pool, which
//! [`init_thread_pool`] starts on Web Workers (`wasm-bindgen-rayon`): the page must be cross-origin isolated (COOP/COEP
//! headers) for shared memory. Without it (the fallback build, for pages that can't share memory), rayon runs
//! everything on the calling thread.
//!
//! A panic or a failed allocation aborts, which leaves the module unusable and, on a thread of the pool, would leave
//! the calling thread waiting forever. So [`set_crash_hooks`] first reports the crash on a `BroadcastChannel`, which the
//! page listens to and answers by restarting the worker.

use ordered_float::NotNan;
use phlite::{
    barcode::{Algorithm, Bar, Method},
    columns::{ColumnRepresentation, HeapColumns, MergedColumns, PivotColumns, SortedColumns},
    fields::{Z2, Z3, Z5, Z7},
    reduction::{Clearing, Standard, Storage},
};
use phlite_complexes::{
    complex::{Chain, Complex, RawChain},
    field::IntField,
};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use wasm_bindgen::prelude::*;

#[cfg(feature = "threads")]
pub use wasm_bindgen_rayon::init_thread_pool;

/// Whether this build has threads (shared memory and a pool started by `initThreadPool`).
#[wasm_bindgen]
pub fn threaded() -> bool {
    cfg!(feature = "threads")
}

// Posting to a BroadcastChannel works from any thread, including one of the pool whose caller is blocked waiting
// for it, and the message is sent even though the thread aborts straight after.
#[wasm_bindgen(inline_js = "
export function report_crash(channel, message) {
  try { const c = new BroadcastChannel(channel); c.postMessage(message); c.close(); } catch (e) {}
}")]
extern "C" {
    fn report_crash(channel: &str, message: JsValue);
}

/// The channel crashes are reported on (in shared memory, so every thread of the pool sees it).
static CRASH_CHANNEL: OnceLock<String> = OnceLock::new();

/// Log panics to the console and report panics and failed allocations on the `BroadcastChannel` named `channel`, as
/// `{kind: "panic", message}` or `{kind: "oom", bytes}` (call once, at start-up).
#[wasm_bindgen]
pub fn set_crash_hooks(channel: String) {
    if CRASH_CHANNEL.set(channel).is_err() {
        return;
    }
    std::panic::set_hook(Box::new(|info| {
        console_error_panic_hook::hook(info);
        let message = js_sys_object(&[("kind", "panic".into()), ("message", info.to_string().into())]);
        report_crash(CRASH_CHANNEL.get().unwrap(), message);
    }));
    // Allocate as little as possible here: the heap is probably full
    std::alloc::set_alloc_error_hook(|layout| {
        let message = js_sys_object(&[("kind", "oom".into()), ("bytes", (layout.size() as f64).into())]);
        report_crash(CRASH_CHANNEL.get().unwrap(), message);
    });
}

/// A plain JavaScript object with the given properties.
fn js_sys_object(properties: &[(&str, JsValue)]) -> JsValue {
    let object = js_sys::Object::new();
    for (key, value) in properties {
        let _ = js_sys::Reflect::set(&object, &JsValue::from_str(key), value);
    }
    object.into()
}

/// The number of threads in the global pool.
#[wasm_bindgen]
pub fn n_threads() -> usize {
    rayon::current_num_threads()
}

/// Crash on purpose, to test how the page recovers: `"panic"` (on this thread), `"pool"` (a panic on a thread of the
/// pool, while this thread waits for it) or `"oom"` (run out of memory).
#[wasm_bindgen]
pub fn crash_for_testing(how: &str) {
    match how {
        "panic" => panic!("a test panic"),
        "pool" => {
            // The pool runs the first closure on one of its threads, while this one waits
            rayon::join(|| panic!("a test panic on a pool thread"), || ());
        }
        "oom" => {
            let mut blocks: Vec<Vec<u8>> = vec![];
            loop {
                blocks.push(vec![1u8; 1 << 28]);
            }
        }
        _ => {}
    }
}

// ---- Options ----

/// How to compute: the reduction algorithm and its options, the method and whether to compute representatives.
/// Every field is optional; a missing one takes the pipeline's default (the same as its Python pipeline's
/// `Algorithm.serial()`, or `Algorithm.parallel()` for the parallel algorithm).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Options {
    /// `"standard"`, `"clearing"` (the default) or `"parallel"` (parallel clearing).
    pub algorithm: Option<String>,
    /// `"merged"`, `"heap"`, `"sorted"` or `"pivot"`.
    pub columns: Option<String>,
    pub cache: Option<bool>,
    pub store_r: Option<bool>,
    pub skip_zero_apparent_pairs: Option<bool>,
    /// `"locking"` or `"lock-free"`, for the parallel algorithm.
    pub storage: Option<String>,
    /// `"cohomology"` (the default) or `"homology"`.
    pub method: Option<String>,
    pub representatives: bool,
    /// Find dimension 0 by union-find (Rips, images and the lazy network complexes; the default there).
    pub union_find: Option<bool>,
    /// Build the matrices in parallel (by default, exactly when the algorithm is parallel clearing).
    pub parallel_setup: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Standard,
    Clearing,
    Parallel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Columns {
    Merged,
    Heap,
    Sorted,
    Pivot,
}

/// A pipeline's defaults, as in Python (`phlite.core.defaults()`).
#[derive(Debug, Clone, Copy)]
struct Defaults {
    columns: Columns,
    cache: bool,
    store_r: bool,
    /// Whether the matrices know the rank of every row, which pivot columns need.
    row_ranks: bool,
    /// Whether dimension 0 is found by union-find by default, or `None` if the pipeline can't.
    union_find: Option<bool>,
    /// Whether the pipeline can build its matrices in parallel.
    parallel_setup: bool,
}

const RIPS_DEFAULTS: Defaults = Defaults {
    columns: Columns::Heap,
    cache: false,
    store_r: false,
    row_ranks: false,
    union_find: Some(true),
    parallel_setup: true,
};
const GRPPH_DEFAULTS: Defaults = Defaults {
    columns: Columns::Merged,
    cache: true,
    store_r: false,
    row_ranks: false,
    union_find: None,
    parallel_setup: false,
};
/// The lazy network complexes' (directed flag, ordered tuples, Dowker), as `phlite.networks`'.
const NETWORK_DEFAULTS: Defaults = Defaults {
    columns: Columns::Merged,
    cache: true,
    store_r: false,
    row_ranks: false,
    union_find: Some(true),
    parallel_setup: true,
};
const IMAGE_DEFAULTS: Defaults = Defaults {
    columns: Columns::Merged,
    cache: false,
    store_r: true,
    row_ranks: false,
    union_find: Some(true),
    parallel_setup: true,
};
const COMPLEX_DEFAULTS: Defaults = Defaults {
    columns: Columns::Pivot,
    cache: false,
    store_r: true,
    row_ranks: true,
    union_find: None,
    parallel_setup: false,
};

/// The resolved configuration.
#[derive(Debug, Clone)]
struct Config {
    kind: Kind,
    columns: Columns,
    cache: bool,
    store_r: bool,
    skip_zero_apparent_pairs: bool,
    storage: Storage,
    method: Method,
    representatives: bool,
    union_find: bool,
    parallel_setup: bool,
    /// Whether the pipeline has a choice of setup (to describe).
    has_setup: bool,
}

/// An error for JavaScript, from a message or from any of phlite's errors.
fn err(message: impl std::fmt::Display) -> JsError {
    JsError::new(&message.to_string())
}

impl Config {
    fn resolve(options: JsValue, defaults: Defaults) -> Result<Self, JsError> {
        let options: Options = if options.is_undefined() || options.is_null() {
            Options::default()
        } else {
            serde_wasm_bindgen::from_value(options).map_err(|e| err(format!("Bad options: {e}")))?
        };
        let kind = match options.algorithm.as_deref().unwrap_or("clearing") {
            "standard" => Kind::Standard,
            "clearing" => Kind::Clearing,
            "parallel" => Kind::Parallel,
            other => return Err(err(format!("Unknown algorithm {other:?}"))),
        };
        let columns = match options.columns.as_deref() {
            None => {
                // As in the Python presets: only serial clearing uses pivot columns
                if defaults.columns == Columns::Pivot && kind != Kind::Clearing {
                    Columns::Merged
                } else {
                    defaults.columns
                }
            }
            Some("merged") => Columns::Merged,
            Some("heap") => Columns::Heap,
            Some("sorted") => Columns::Sorted,
            Some("pivot") => {
                if kind != Kind::Clearing {
                    return Err(err("Pivot columns are only used by serial clearing"));
                }
                if !defaults.row_ranks {
                    return Err(err(
                        "Pivot columns need the rank of every row, which this pipeline's matrices don't know",
                    ));
                }
                Columns::Pivot
            }
            Some(other) => return Err(err(format!("Unknown columns {other:?}"))),
        };
        let store_r = options
            .store_r
            .unwrap_or(defaults.store_r && kind == Kind::Clearing);
        if store_r && kind != Kind::Clearing {
            return Err(err("Storing R is only supported by serial clearing"));
        }
        let skip = options
            .skip_zero_apparent_pairs
            .unwrap_or(kind != Kind::Standard);
        if skip && kind == Kind::Standard {
            return Err(err(
                "The standard algorithm can't skip zero-length apparent pairs",
            ));
        }
        let storage = match options.storage.as_deref().unwrap_or("locking") {
            "locking" => Storage::Locking,
            "lock-free" => Storage::LockFree,
            other => return Err(err(format!("Unknown storage {other:?}"))),
        };
        let method = match options.method.as_deref().unwrap_or("cohomology") {
            "cohomology" => Method::Cohomology,
            "homology" => Method::Homology,
            other => return Err(err(format!("Unknown method {other:?}"))),
        };
        let union_find = match (options.union_find, defaults.union_find) {
            (Some(true), None) => return Err(err("This pipeline has no union-find for dimension 0")),
            (Some(u), Some(_)) => u,
            (_, d) => d.unwrap_or(false),
        };
        let parallel_setup = options.parallel_setup.unwrap_or(kind == Kind::Parallel);
        if parallel_setup && !defaults.parallel_setup {
            return Err(err("This pipeline has no parallel setup"));
        }
        if parallel_setup && !threaded() {
            return Err(err("A parallel setup needs threads, which this page has not got"));
        }
        Ok(Self {
            kind,
            columns,
            cache: options.cache.unwrap_or(defaults.cache),
            store_r,
            skip_zero_apparent_pairs: skip,
            storage,
            method,
            representatives: options.representatives,
            union_find,
            parallel_setup,
            has_setup: defaults.parallel_setup,
        })
    }

    fn run<V: Visitor>(&self, visitor: V) -> V::Output {
        match self.columns {
            Columns::Merged => self.run_with(MergedColumns, visitor),
            Columns::Heap => self.run_with(HeapColumns, visitor),
            Columns::Sorted => self.run_with(SortedColumns, visitor),
            Columns::Pivot => self.run_with(PivotColumns, visitor),
        }
    }

    fn run_with<R: ColumnRepresentation, V: Visitor>(&self, columns: R, visitor: V) -> V::Output {
        let clearing = |columns: R| {
            Clearing::new()
                .with_columns(columns)
                .cache_columns(self.cache)
                .store_r(self.store_r)
                .skip_zero_apparent_pairs(self.skip_zero_apparent_pairs)
        };
        match self.kind {
            Kind::Standard => visitor.visit(Algorithm::Standard(
                Standard::new()
                    .with_columns(columns)
                    .cache_columns(self.cache),
            )),
            Kind::Clearing => visitor.visit(Algorithm::Clearing(clearing(columns))),
            Kind::Parallel => visitor.visit(Algorithm::ParallelClearing(
                clearing(columns).parallel().storage(self.storage),
            )),
        }
    }
}

/// Something to do with an [`Algorithm`] (a trait rather than a closure, since the columns are a type parameter).
trait Visitor {
    type Output;
    fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output;
}

// ---- Results ----

/// A bar, with cells given as small arrays whose meaning depends on the pipeline:
/// the vertices of a simplex (Rips), the nodes of a path (GrPPH), the doubled grid coordinates `[x, y]` of a cubical
/// cell (images; even coordinates are pixels) or the index of a cell (explicit complexes).
#[derive(Debug, Serialize)]
pub struct OutBar {
    pub dim: usize,
    pub birth: f64,
    /// `null` for an essential bar.
    pub death: Option<f64>,
    pub birth_cell: Vec<u32>,
    pub death_cell: Option<Vec<u32>>,
    /// A representative cycle as `[coefficient, cell]` pairs, if representatives were asked for.
    pub rep: Option<Vec<(u32, Vec<u32>)>>,
    /// For extended persistence: `"ordinary"`, `"relative"`, `"extended+"` or `"extended-"` (absent otherwise).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
}

#[derive(Debug, Serialize)]
pub struct Barcode {
    pub bars: Vec<OutBar>,
    /// What was computed, in words (sizes and the resolved algorithm).
    pub summary: String,
    /// The filtration's edges, to draw the complex at any value (as typed arrays, see [`FiltrationEdges`]).
    #[serde(skip)]
    pub edges: Option<FiltrationEdges>,
}

/// The edges of the filtration a barcode was computed from, sorted by when they enter, so that the page can draw the
/// complex at any value from the very values phlite used: the edge `pairs[2k] → pairs[2k + 1]` at `values[k]` (both
/// ways round for a flag filtration of points; one way for a digraph's), with each point's birth if not all are born
/// at 0 (weighted Rips). Edges that never enter are left out.
#[derive(Debug, Default)]
pub struct FiltrationEdges {
    pairs: Vec<u32>,
    values: Vec<f64>,
    births: Option<Vec<f64>>,
}

impl FiltrationEdges {
    fn from_unsorted(mut edges: Vec<(u32, u32, f64)>, births: Option<Vec<f64>>) -> Self {
        edges.retain(|e| e.2.is_finite());
        edges.sort_by(|a, b| a.2.total_cmp(&b.2));
        Self {
            pairs: edges.iter().flat_map(|&(a, b, _)| [a, b]).collect(),
            values: edges.iter().map(|e| e.2).collect(),
            births,
        }
    }

    /// Every pair of points of a (weighted) Rips filtration.
    fn flag<D: phlite_clouds::rips::Distances>(distances: &D) -> Self {
        let n = distances.n_points();
        let edges = (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| (i as u32, j as u32, distances.distance(i, j).into_inner())))
            .collect();
        let births = D::HAS_BIRTHS.then(|| (0..n).map(|v| distances.birth(v).into_inner()).collect());
        Self::from_unsorted(edges, births)
    }

    fn to_js(&self) -> JsValue {
        js_sys_object(&[
            ("pairs", js_sys::Uint32Array::from(&self.pairs[..]).into()),
            ("values", js_sys::Float64Array::from(&self.values[..]).into()),
            (
                "births",
                self.births
                    .as_ref()
                    .map_or(JsValue::NULL, |b| js_sys::Float64Array::from(&b[..]).into()),
            ),
        ])
    }
}

/// Filtrations with more points than this aren't drawn (and their edges not sent).
const DRAWN_POINTS: usize = 1200;

fn to_js(barcode: Barcode) -> Result<JsValue, JsError> {
    let value = barcode
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|e| err(e.to_string()))?;
    if let Some(edges) = &barcode.edges {
        let _ = js_sys::Reflect::set(&value, &JsValue::from_str("edges"), &edges.to_js());
    }
    Ok(value)
}

/// Translate bars, dropping those of length zero, with `cell` describing a cell, `dim` its dimension and `value`
/// turning filtration values into output values.
fn translate<C: Copy, CF: IntField>(
    bars: Vec<Bar<C, NotNan<f64>, CF>>,
    dim: impl Fn(C) -> usize,
    cell: impl Fn(C) -> Vec<u32>,
    value: impl Fn(f64) -> f64,
) -> Vec<OutBar> {
    bars.into_iter()
        .filter(|bar| bar.death.is_none_or(|(_, d)| d != bar.birth_value))
        .map(|bar| OutBar {
            dim: dim(bar.birth),
            birth: value(bar.birth_value.into_inner()),
            death: bar.death.map(|(_, d)| value(d.into_inner())),
            birth_cell: cell(bar.birth),
            death_cell: bar.death.map(|(c, _)| cell(c)),
            rep: bar.representative.map(|rep| {
                rep.into_iter()
                    .map(|(coeff, c)| (coeff.to_int() as u32, cell(c)))
                    .collect()
            }),
            kind: None,
        })
        .collect()
}

fn describe(config: &Config) -> String {
    let kind = match config.kind {
        Kind::Standard => "standard",
        Kind::Clearing => "clearing",
        Kind::Parallel => "parallel clearing",
    };
    let columns = match config.columns {
        Columns::Merged => "merged",
        Columns::Heap => "heap",
        Columns::Sorted => "sorted",
        Columns::Pivot => "pivot",
    };
    let mut s = format!(
        "{} by {kind}, {columns} columns",
        match config.method {
            Method::Cohomology => "cohomology",
            Method::Homology => "homology",
        }
    );
    if config.cache {
        s += ", cached";
    }
    if config.store_r {
        s += ", storing R";
    }
    if config.union_find {
        s += ", union-find in dimension 0";
    }
    if config.has_setup && config.parallel_setup != (config.kind == Kind::Parallel) {
        s += if config.parallel_setup { ", parallel setup" } else { ", serial setup" };
    }
    if config.kind == Kind::Parallel {
        s += &format!(
            ", {} storage on {}",
            match config.storage {
                Storage::LockFree => "lock-free",
                _ => "locking",
            },
            match rayon::current_num_threads() {
                1 => "1 thread".to_string(),
                n => format!("{n} threads"),
            }
        );
    }
    s
}

// ---- Vietoris–Rips ----

/// Vietoris–Rips persistence.
///
/// * `coords`: `n × d` point coordinates, row by row, with `d = point_dim`; or, with `point_dim = 0`, an `n × n`
///   distance matrix (row by row, symmetric).
/// * `max_dim`: the top dimension of homology.
/// * `threshold`: only build the complex up to this diameter (`undefined` or infinite for no limit).
/// * `metric`: for coordinates, `"euclidean"`, `"manhattan"` or `"chebyshev"`.
/// * `dtm_k`: if given, DTM-Rips: weighted Rips with each point weighted by its distance to measure over its `dtm_k`
///   nearest neighbours (itself included, `q = 2`), as `phlite.clouds.rips(weights=dtm(k=dtm_k))`.
#[wasm_bindgen]
pub fn rips(
    coords: &[f64],
    point_dim: usize,
    max_dim: usize,
    threshold: Option<f64>,
    metric: &str,
    dtm_k: Option<usize>,
    options: JsValue,
) -> Result<JsValue, JsError> {
    let config = Config::resolve(options, RIPS_DEFAULTS)?;
    let metric_name = metric;
    let distances = read_distances(coords, point_dim, metric)?;
    let n = distances.len();
    if n == 0 {
        return to_js(Barcode {
            bars: vec![],
            summary: "No points".into(),
            edges: None,
        });
    }
    // usize is 32 bits here, so index simplices by u64: up to 65 534 points for H₂ rather than 254
    if !phlite_clouds::rips::RipsIndex::<u64>::fits(n, max_dim + 1) {
        return Err(err(format!(
            "Too many points ({n}) for simplices of dimension {}",
            max_dim + 1
        )));
    }
    let threshold = not_nan(threshold.unwrap_or(f64::INFINITY))?;
    let weights = match dtm_k {
        None => None,
        Some(k) => Some(
            phlite_clouds::rips::distance_to_measure(
                n,
                |i| distances[i].iter().map(|d| d.into_inner()).collect(),
                k,
                2.0,
            )
            .map_err(err)?,
        ),
    };

    struct V<D> {
        distances: D,
        max_dim: usize,
        threshold: NotNan<f64>,
        method: Method,
        representatives: bool,
        union_find: bool,
        parallel_setup: bool,
    }
    impl<D: phlite_clouds::rips::Distances> Visitor for V<D> {
        type Output = Vec<phlite_clouds::rips::RipsBar<u64>>;
        fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
            phlite_clouds::rips::rips_barcode_with::<_, u64, _>(
                self.distances,
                self.max_dim,
                self.threshold,
                self.method,
                algorithm,
                self.representatives,
                self.union_find,
                self.parallel_setup,
                true,
            )
        }
    }
    let (method, representatives) = (config.method, config.representatives);
    let (union_find, parallel_setup) = (config.union_find, config.parallel_setup);
    // The filtration's edges, from the distances the barcode is computed from
    let drawn = n <= DRAWN_POINTS;
    let (bars, edges) = match &weights {
        None => {
            let edges = drawn.then(|| FiltrationEdges::flag(&distances));
            (config.run(V { distances, max_dim, threshold, method, representatives, union_find, parallel_setup }), edges)
        }
        Some(weights) => {
            let distances = phlite_clouds::rips::Weighted::new(distances, weights).map_err(err)?;
            let edges = drawn.then(|| FiltrationEdges::flag(&distances));
            let v = V { distances, max_dim, threshold, method, representatives, union_find, parallel_setup };
            (config.run(v), edges)
        }
    };
    let bars = translate::<_, Z2>(
        bars,
        |s| s.dimension(n),
        |s| s.vertices(n).iter().map(|&v| v as u32).collect(),
        |v| v,
    );
    to_js(Barcode {
        bars,
        summary: format!(
            "{n} points, dimensions 0–{max_dim}{}{}; {}",
            if point_dim > 0 && metric_name != "euclidean" { format!(", {metric_name} metric") } else { String::new() },
            dtm_k.map_or(String::new(), |k| format!(", DTM-weighted (k = {k})")),
            describe(&config)
        ),
        edges,
    })
}

/// The distance matrix of points (`point_dim` coordinates each, in `metric`), or (`point_dim == 0`) a distance matrix
/// given row by row.
fn read_distances(coords: &[f64], point_dim: usize, metric: &str) -> Result<Vec<Vec<NotNan<f64>>>, JsError> {
    use phlite_clouds::rips::Metric;
    let metric = match metric {
        "euclidean" => Metric::Euclidean,
        "manhattan" => Metric::Manhattan,
        "chebyshev" => Metric::Chebyshev,
        other => return Err(err(format!("Unknown metric {other:?}"))),
    };
    if point_dim == 0 {
        let n = (coords.len() as f64).sqrt() as usize;
        if n * n != coords.len() {
            return Err(err("A distance matrix must be square"));
        }
        return (0..n)
            .map(|i| (0..n).map(|j| not_nan(coords[i * n + j])).collect())
            .collect::<Result<Vec<Vec<_>>, _>>();
    }
    if !coords.len().is_multiple_of(point_dim) {
        return Err(err("The coordinates don't divide into points"));
    }
    if !coords.iter().all(|x| x.is_finite()) {
        return Err(err("Coordinates must be finite"));
    }
    let points: Vec<&[f64]> = coords.chunks(point_dim).collect();
    Ok(points.iter().map(|p| points.iter().map(|q| metric.distance(p, q)).collect()).collect())
}

/// The six-pack of the inclusion of the Rips filtration of a subset of the points (`subset`, point indices) into that
/// of all of them (`phlite_clouds::rips::image::rips_six_pack`): bars of the subset's filtration (`kind` `"domain"`),
/// the whole's (`"codomain"`), the image, kernel and cokernel of the map on homology (`"image"`, `"kernel"`,
/// `"cokernel"`) and the pair (`"pair"`), with representatives (lists of simplices) if asked for. Bars have no birth
/// or death cells (empty). Over Z/2, serially (the reductions run in parallel with each other).
#[wasm_bindgen]
pub fn rips_six_pack(
    coords: &[f64],
    point_dim: usize,
    subset: &[u32],
    max_dim: usize,
    threshold: Option<f64>,
    metric: &str,
    options: JsValue,
) -> Result<JsValue, JsError> {
    use phlite::six_pack::{ConeCell, SixPackBar};
    let config = Config::resolve(options, RIPS_DEFAULTS)?;
    let distances = read_distances(coords, point_dim, metric)?;
    let n = distances.len();
    if n == 0 {
        return to_js(Barcode { bars: vec![], summary: "No points".into(), edges: None });
    }
    if !phlite_clouds::rips::RipsIndex::<u64>::fits(n, max_dim + 1) {
        return Err(err(format!("Too many points ({n}) for simplices of dimension {}", max_dim + 1)));
    }
    let mut in_subset = vec![false; n];
    for &v in subset {
        *in_subset.get_mut(v as usize).ok_or_else(|| err(format!("Point {v} isn't one of the {n}")))? = true;
    }
    let threshold = not_nan(threshold.unwrap_or(f64::INFINITY))?;
    let pack = phlite_clouds::rips::image::rips_six_pack::<u64, _>(
        &distances,
        &in_subset,
        max_dim,
        threshold,
        config.representatives,
    );
    let simplex = |s: phlite_clouds::rips::RipsIndex<u64>| -> Vec<u32> { s.vertices(n).iter().map(|&v| v as u32).collect() };
    fn out<C>(
        bars: Vec<SixPackBar<NotNan<f64>, C, Z2>>,
        kind: &'static str,
        max_dim: usize,
        cell: impl Fn(C) -> Vec<u32>,
    ) -> impl Iterator<Item = OutBar> {
        bars.into_iter().filter(move |b| b.dimension <= max_dim).map(move |b| OutBar {
            dim: b.dimension,
            birth: b.birth.into_inner(),
            death: b.death.map(NotNan::into_inner),
            birth_cell: vec![],
            death_cell: None,
            rep: b.representative.map(|rep| rep.into_iter().map(|(_, c)| (1, cell(c))).collect()),
            kind: Some(kind),
        })
    }
    let in_cone = |c: ConeCell<_, _>| match c {
        ConeCell::Codomain(k) => simplex(k),
        ConeCell::Cone(l) => simplex(l),
    };
    let mut bars: Vec<OutBar> = vec![];
    bars.extend(out(pack.domain, "domain", max_dim, simplex));
    bars.extend(out(pack.codomain, "codomain", max_dim, simplex));
    bars.extend(out(pack.image, "image", max_dim, simplex));
    bars.extend(out(pack.kernel, "kernel", max_dim, simplex));
    bars.extend(out(pack.cokernel, "cokernel", max_dim, simplex));
    bars.extend(out(pack.relative, "pair", max_dim, in_cone));
    let edges = (n <= DRAWN_POINTS).then(|| FiltrationEdges::flag(&distances));
    to_js(Barcode {
        bars,
        summary: format!(
            "{} of {n} points, dimensions 0–{max_dim}: the six-pack of the inclusion of their Rips filtrations",
            subset.len()
        ),
        edges,
    })
}

/// Zigzag persistence of cells with lifetimes (`phlite_complexes::zigzag::timed_zigzag`): cell `i` has dimension
/// `dimensions[i]`, faces `indices[indptr[i]..indptr[i + 1]]` (over Z/2, so coefficients don't matter) and lives over
/// `[starts[k], ends[k])` for `k` in `life_indptr[i]..life_indptr[i + 1]` (an end may be infinite). At each event time
/// the zigzag passes through the union (or with `intersection` the intersection) of the complexes before and after.
/// Bars are in time (`null` deaths never die); dimensions up to `max_dim` (all if `None`).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn timed_zigzag(
    dimensions: &[u32],
    indptr: &[u32],
    indices: &[u32],
    life_indptr: &[u32],
    starts: &[f64],
    ends: &[f64],
    max_dim: Option<usize>,
    intersection: bool,
) -> Result<JsValue, JsError> {
    use phlite::barcode::Method;
    use phlite_complexes::zigzag::{timed_zigzag as zigzag, Join, TimedCell};
    let n = dimensions.len();
    if indptr.len() != n + 1 || life_indptr.len() != n + 1 || starts.len() != ends.len() {
        return Err(err("The cells' faces and lifetimes don't match their number"));
    }
    if indices.iter().any(|&f| f as usize >= n) {
        return Err(err("A face is out of range"));
    }
    let cells: Vec<TimedCell<usize>> = (0..n)
        .map(|i| TimedCell {
            cell: i,
            dimension: dimensions[i] as usize,
            faces: indices[indptr[i] as usize..indptr[i + 1] as usize].iter().map(|&f| f as usize).collect(),
            lifetimes: (life_indptr[i] as usize..life_indptr[i + 1] as usize).map(|k| (starts[k], ends[k])).collect(),
        })
        .collect();
    let join = if intersection { Join::Intersection } else { Join::Union };
    let (bars, times) = zigzag(&cells, join, Method::Cohomology, Algorithm::Clearing(phlite::reduction::Clearing::new()), true)
        .map_err(|e| err(e.to_string()))?;
    let out: Vec<OutBar> = bars
        .into_iter()
        .filter(|b| max_dim.is_none_or(|d| b.dimension <= d))
        .map(|b| OutBar {
            dim: b.dimension,
            birth: b.birth,
            death: b.death.is_finite().then_some(b.death),
            birth_cell: vec![],
            death_cell: None,
            rep: None,
            kind: None,
        })
        .collect();
    to_js(Barcode {
        summary: format!(
            "{n} cells with lifetimes, {} event times, joined at each by {}",
            times.len(),
            if intersection { "intersections" } else { "unions" }
        ),
        bars: out,
        edges: None,
    })
}

/// A zigzag barcode in levels (frame `i` at `2 i`, see `phlite_complexes::zigzag::LevelBar`) as bars over frames:
/// alive in frames `b` to `d` is `[b, d + 1)`, the join of frames `i` and `i + 1` counting as `i + 0.5`, and `null`
/// deaths reaching the last frame.
fn frame_bars(bars: Vec<phlite_complexes::zigzag::LevelBar>, n_frames: usize) -> Vec<OutBar> {
    let last = 2 * n_frames.saturating_sub(1);
    bars.into_iter()
        .map(|b| OutBar {
            dim: b.dimension,
            birth: b.birth as f64 / 2.0,
            death: (b.death < last).then(|| (b.death + 1) as f64 / 2.0),
            birth_cell: vec![],
            death_cell: None,
            rep: None,
            kind: None,
        })
        .collect()
}

/// Zigzag persistence of sliding windows (`phlite_clouds::zigzag::cloud_zigzag`, by FastZigzag): the complexes, at
/// scale `threshold` (simplices up to dimension `max_dim + 1`), of the windows of `window` consecutive points starting
/// every `step` points, each joined to the next by their union (`K_0 -> K_0 ∪ K_1 <- K_1 -> ...`) or with
/// `intersection` their intersection. `complex` is `rips` (a diameter, in `metric`, or of a distance matrix when
/// `point_dim` is 0), `cech`, `alpha` or `delaunay-cech` (a radius; alpha and Delaunay–Čech in the plane or space), or
/// `witness` (each window's points as landmarks, every point a witness; alpha squared). Bars are over windows (see
/// [`frame_bars`]). Over Z/2, no representatives.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn cloud_zigzag(
    coords: &[f64],
    point_dim: usize,
    window: usize,
    step: usize,
    threshold: f64,
    max_dim: usize,
    metric: &str,
    complex: &str,
    intersection: bool,
) -> Result<JsValue, JsError> {
    use phlite_clouds::witness::Witness;
    use phlite_clouds::zigzag::{self as zz, Frame, PointFiltration, RipsDistances, WitnessFiltration};
    use phlite_complexes::zigzag::Join;
    let n = if point_dim == 0 { (coords.len() as f64).sqrt() as usize } else { coords.len() / point_dim.max(1) };
    if window == 0 || window > n {
        return Err(err(format!("The window must have between 1 and {n} points")));
    }
    if step == 0 {
        return Err(err("The step must be at least one point"));
    }
    if threshold.is_nan() || threshold < 0.0 {
        return Err(err("Give a threshold (a scale) for the complexes"));
    }
    if point_dim == 0 && complex != "rips" {
        return Err(err("A distance matrix has only Rips complexes"));
    }
    let points: Vec<Vec<f64>> = if point_dim == 0 { vec![] } else { coords.chunks(point_dim).map(<[f64]>::to_vec).collect() };
    let frames: Vec<Frame> = (0..=n - window)
        .step_by(step)
        .map(|i| {
            let labels: Vec<u32> = (i as u32..(i + window) as u32).collect();
            let points = if points.is_empty() { vec![] } else { points[i..i + window].to_vec() };
            Frame { labels, points }
        })
        .collect();
    let join = if intersection { Join::Intersection } else { Join::Union };
    fn run<F: PointFiltration>(frames: &[Frame], f: &F, t: f64, d: usize, join: Join) -> Result<Vec<phlite_complexes::zigzag::LevelBar>, JsError> {
        zz::cloud_zigzag(frames, f, t, d, join, Algorithm::Clearing(phlite::reduction::Clearing::new())).map_err(|e| err(e.to_string()))
    }
    let (bars, name) = match complex {
        "rips" => (run(&frames, &RipsDistances { distances: read_distances(coords, point_dim, metric)? }, threshold, max_dim, join)?, "Rips"),
        "cech" => (run(&frames, &zz::Cech, threshold, max_dim, join)?, "Čech"),
        "alpha" => (run(&frames, &zz::Alpha, threshold, max_dim, join)?, "alpha"),
        "delaunay-cech" => (run(&frames, &zz::DelaunayCech, threshold, max_dim, join)?, "Delaunay–Čech"),
        "witness" => {
            let f = WitnessFiltration { witnesses: points.clone(), kind: Witness::Relaxed };
            (run(&frames, &f, threshold, max_dim, join)?, "witness")
        }
        other => return Err(err(format!("Unknown complex {other:?}"))),
    };
    to_js(Barcode {
        bars: frame_bars(bars, frames.len()),
        summary: format!(
            "{} windows of {window} of {n} points (every {step}), {name} complexes at scale {threshold}, joined by {}",
            frames.len(),
            if intersection { "intersections" } else { "unions" }
        ),
        edges: None,
    })
}

/// Zigzag persistence of moving points (`phlite_clouds::zigzag::cloud_zigzag` on `moving_points`): `n_frames` frames
/// of the same points (point `j` of every frame the same point), concatenated in `coords`, each frame's complex at
/// scale `threshold`: `rips` (in `metric`), `cech`, `alpha` or `delaunay-cech`, joined to the next by their union or
/// with `intersection` their intersection. Bars are over frames (see [`frame_bars`]).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn moving_zigzag(
    coords: &[f64],
    point_dim: usize,
    n_frames: usize,
    threshold: f64,
    max_dim: usize,
    metric: &str,
    complex: &str,
    intersection: bool,
) -> Result<JsValue, JsError> {
    use phlite_clouds::rips::Metric;
    use phlite_clouds::zigzag::{self as zz, moving_points, PointFiltration};
    use phlite_complexes::zigzag::Join;
    if point_dim == 0 || n_frames == 0 || !coords.len().is_multiple_of(point_dim * n_frames) {
        return Err(err("The frames' coordinates don't divide into points"));
    }
    if threshold.is_nan() || threshold < 0.0 {
        return Err(err("Give a threshold (a scale) for the complexes"));
    }
    let per_frame = coords.len() / n_frames;
    let times: Vec<Vec<Vec<f64>>> =
        coords.chunks(per_frame).map(|f| f.chunks(point_dim).map(<[f64]>::to_vec).collect()).collect();
    let frames = moving_points(&times);
    let join = if intersection { Join::Intersection } else { Join::Union };
    type Filtration<'a> = &'a dyn Fn(&zz::Frame, usize, f64) -> Result<Vec<(f64, Vec<u32>)>, phlite_clouds::CloudError>;
    let run = |f: Filtration<'_>| {
        zz::cloud_zigzag(&frames, &f, threshold, max_dim, join, Algorithm::Clearing(phlite::reduction::Clearing::new()))
            .map_err(|e| err(e.to_string()))
    };
    let metric = match metric {
        "euclidean" => Metric::Euclidean,
        "manhattan" => Metric::Manhattan,
        "chebyshev" => Metric::Chebyshev,
        other => return Err(err(format!("Unknown metric {other:?}"))),
    };
    let (bars, name) = match complex {
        "rips" => (run(&|f, top, t| zz::Rips { metric }.simplices(f, top, t))?, "Rips"),
        "cech" => (run(&|f, top, t| zz::Cech.simplices(f, top, t))?, "Čech"),
        "alpha" => (run(&|f, top, t| zz::Alpha.simplices(f, top, t))?, "alpha"),
        "delaunay-cech" => (run(&|f, top, t| zz::DelaunayCech.simplices(f, top, t))?, "Delaunay–Čech"),
        other => return Err(err(format!("Unknown complex {other:?}"))),
    };
    to_js(Barcode {
        bars: frame_bars(bars, n_frames),
        summary: format!(
            "{n_frames} frames of {} moving points, {name} complexes at scale {threshold}, joined by {}",
            per_frame / point_dim,
            if intersection { "intersections" } else { "unions" }
        ),
        edges: None,
    })
}

/// Zigzag persistence of a temporal network (`phlite_networks::zigzag::network_zigzag`, by FastZigzag): each edge
/// `sources[i] → targets[i]` is active at time `weights[i]`; snapshot `k` holds the edges active in
/// `[start + k step, start + k step + width)` (from the earliest time, while windows start by the latest), and the
/// nodes they touch, as its clique complex (or with `directed`, its directed flag complex), up to dimension
/// `max_dim + 1`, joined to the next by their union or with `intersection` their intersection. Bars are over
/// snapshots (see [`frame_bars`]).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn network_zigzag(
    n_vertices: u32,
    sources: &[u32],
    targets: &[u32],
    weights: &[f64],
    directed: bool,
    width: f64,
    step: f64,
    max_dim: usize,
    intersection: bool,
) -> Result<JsValue, JsError> {
    use phlite_complexes::zigzag::Join;
    use phlite_networks::zigzag::{network_zigzag as zigzag, NetworkComplex, Snapshot};
    let edges = read_edges(n_vertices, sources, targets, weights)?;
    if !(width > 0.0 && step > 0.0) {
        return Err(err("The window's width and step must be positive"));
    }
    if edges.is_empty() {
        return Err(err("The network has no edges"));
    }
    let start = edges.iter().map(|e| e.2).fold(f64::INFINITY, f64::min);
    let end = edges.iter().map(|e| e.2).fold(f64::NEG_INFINITY, f64::max);
    let n_snapshots = ((end - start) / step).floor() as usize + 1;
    if n_snapshots > 2000 {
        return Err(err(format!("{n_snapshots} snapshots is too many: take a longer step")));
    }
    let snapshots: Vec<Snapshot> = (0..n_snapshots)
        .map(|k| {
            let t = start + k as f64 * step;
            Snapshot::new([], edges.iter().filter(|e| t <= e.2 && e.2 < t + width).map(|e| (e.0, e.1)))
        })
        .collect();
    let complex = if directed { NetworkComplex::DirectedFlag } else { NetworkComplex::Clique };
    let join = if intersection { Join::Intersection } else { Join::Union };
    let bars = zigzag(&snapshots, complex, max_dim, join, Algorithm::Clearing(phlite::reduction::Clearing::new()));
    to_js(Barcode {
        bars: frame_bars(bars, n_snapshots),
        summary: format!(
            "{n_snapshots} snapshot{} of the edges active in windows of {width} every {step} from {start}, {} complexes, joined by {}",
            if n_snapshots == 1 { "" } else { "s" },
            if directed { "directed flag" } else { "clique" },
            if intersection { "intersections" } else { "unions" }
        ),
        edges: None,
    })
}

/// Zigzag persistence of a video (`phlite_images::zigzag::video_zigzag`): `n_frames` frames of `width` × `height`
/// pixels (row by row, frame after frame), each cut at `threshold` (pixels at most it, or with `superlevel` at least),
/// as cubical complexes, joined frame to frame (`K_0 -> K_0 ∪ K_1 <- K_1 -> ...`). Bars are over frames: alive in
/// frames `b` to `d` is `[b, d + 1)`, a union between frames `i` and `i + 1` counting as `i + 0.5`; `null` deaths reach
/// the last frame. Over Z/2, no representatives.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn video_zigzag(
    pixels: &[f64],
    width: usize,
    height: usize,
    n_frames: usize,
    threshold: f64,
    superlevel: bool,
    construction: &str,
    periodic: bool,
    intersection: bool,
) -> Result<JsValue, JsError> {
    use phlite_complexes::zigzag::Join;
    use phlite_images::cubical::{Construction, Filtration};
    if width == 0 || height == 0 || pixels.len() != width * height * n_frames {
        return Err(err("The frames' size doesn't match their pixels"));
    }
    let construction = match construction {
        "T" => Construction::T,
        "V" => Construction::V,
        other => return Err(err(format!("Unknown construction {other:?}"))),
    };
    let filtration = if superlevel { Filtration::Superlevel } else { Filtration::Sublevel };
    let max_dim = if periodic { 2 } else { 1 };
    let bars = phlite_images::zigzag::video_zigzag(
        pixels,
        &[height, width],
        &[periodic, periodic],
        threshold,
        construction,
        filtration,
        max_dim,
        if intersection { Join::Intersection } else { Join::Union },
        Algorithm::Clearing(phlite::reduction::Clearing::new()),
    )
    .map_err(|e| err(e.to_string()))?;
    let bars = frame_bars(bars, n_frames);
    to_js(Barcode {
        bars,
        summary: format!(
            "{n_frames} frames of {width}×{height}, cut at {threshold} ({}, {}-construction{}), joined frame to frame by {}",
            if superlevel { "bright pixels" } else { "dark pixels" },
            if construction == Construction::T { "T" } else { "V" },
            if periodic { ", wrapped round" } else { "" },
            if intersection { "intersections" } else { "unions" }
        ),
        edges: None,
    })
}

/// An entry of a page of a spectral sequence: `null` if not determined, else its rank and torsion (invariant factors,
/// as strings: they may not fit a JavaScript number).
#[derive(Serialize)]
struct GroupOut {
    rank: usize,
    torsion: Vec<String>,
}

fn group_out(g: &phlite::integral::Group) -> GroupOut {
    GroupOut { rank: g.rank, torsion: g.torsion.iter().map(u128::to_string).collect() }
}

#[derive(Serialize)]
struct GeneratorOut {
    /// `null` for a free generator
    order: Option<String>,
    /// `[coefficient, tuple]`, the tuple as node indices
    chain: Vec<(String, Vec<u32>)>,
}

#[derive(Serialize)]
struct EntryOut {
    l: usize,
    k: usize,
    group: GroupOut,
    /// `null` if there were too many tuples to compute them
    generators: Option<Vec<GeneratorOut>>,
}

#[derive(Serialize)]
struct DifferentialOut {
    /// From `(l, k)` to `(l - r, k - 1)`
    from: (usize, usize),
    to: (usize, usize),
    image: GroupOut,
}

#[derive(Serialize)]
struct PageOut {
    r: usize,
    /// `entries[l][k]`: `null` where not determined by tuples up to `l_max`
    table: Vec<Vec<Option<GroupOut>>>,
    nonzero: Vec<EntryOut>,
    differentials: Vec<DifferentialOut>,
}

/// The magnitude-path spectral sequence of a digraph (`phlite_networks::mpss`; Asao, Hepworth and Roff): pages
/// `E^1` (magnitude homology), `E^2` (bigraded path homology), ... up to `r_max` or until it degenerates, each entry
/// `E^r_{k,l}` (degree `k`, length `l`) as a group, over `Z/modulus` or (`modulus` 0) the integers, with a generator
/// for each cyclic summand (chains of tuples of nodes) while the complex has at most `generator_tuples` tuples, and the
/// non-zero differentials `d^r: E^r_{k,l} -> E^r_{k-1,l-r}` with their images. Edge lengths are 1, or (`weighted`)
/// the weights, which must then be positive integers ([`magnitude_graph`]). Computed once; [`MpssSession`] keeps the
/// work to change the length.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn mpss(
    n: u32,
    sources: &[u32],
    targets: &[u32],
    weights: &[f64],
    weighted: bool,
    l_max: usize,
    modulus: u32,
    r_max: usize,
    generator_tuples: usize,
) -> Result<JsValue, JsError> {
    MpssSession::new(n, sources, targets, weights, weighted, modulus)?.pages(l_max, r_max, generator_tuples)
}

/// The MPSS of one digraph, kept between lengths: raising the length lists only the new tuples and keeps every entry
/// computed (`phlite_networks::mpss::Mpss`); lowering it is free.
#[wasm_bindgen]
pub struct MpssSession {
    session: phlite_networks::mpss::Mpss,
    modulus: Option<u64>,
    n: u32,
    n_edges: usize,
    weighted: bool,
}

#[wasm_bindgen]
impl MpssSession {
    /// A session for the digraph (as [`mpss`]), over `Z/modulus` or (`modulus` 0) the integers.
    #[wasm_bindgen(constructor)]
    pub fn new(
        n: u32,
        sources: &[u32],
        targets: &[u32],
        weights: &[f64],
        weighted: bool,
        modulus: u32,
    ) -> Result<MpssSession, JsError> {
        let modulus = match modulus {
            0 => None,
            p if phlite_networks::magnitude::MODULI.contains(&(p as u64)) => Some(p as u64),
            p => return Err(err(format!("Unsupported modulus {p}: 0 (the integers), 2, 3, 5, 7, 11, 13 or 251"))),
        };
        let (graph, n_edges) = magnitude_graph(n, sources, targets, weights, weighted)?;
        Ok(MpssSession { session: phlite_networks::mpss::Mpss::new(graph, None, modulus), modulus, n, n_edges, weighted })
    }

    /// The pages for tuples up to `l_max` (as [`mpss`] returns them), with `tuple_counts`: how many tuples there are
    /// of each length up to `l_max + 1` (the next length's, to say what raising it would cost).
    pub fn pages(&self, l_max: usize, r_max: usize, generator_tuples: usize) -> Result<JsValue, JsError> {
        use phlite::spectral::SpectralBackend;
        let backend = self.session.view(l_max);
        let counts = self.session.tuple_counts(l_max + 1);
        let n_tuples: usize = counts[..=l_max].iter().sum();
        let with_generators = n_tuples <= generator_tuples;
        let overflow = |e: phlite::integral::Overflow| err(e.to_string());
        let (n_steps, n_degrees) = (backend.n_steps(), backend.n_degrees());
        let mut pages = vec![];
        let last = backend.degenerates_at().map_or(r_max, |d| d.min(r_max)).max(1);
        for r in 1..=last {
            let mut table = vec![];
            let mut nonzero = vec![];
            let mut differentials = vec![];
            for l in 0..n_steps {
                let mut row = vec![];
                for k in 0..n_degrees.min(l + 1) {
                    let entry = backend.entry(r, l, k).map_err(overflow)?;
                    if let Some(group) = &entry {
                        if !group.is_zero() {
                            let generators = if with_generators {
                                backend.generators(r, l, k).map_err(overflow)?.map(|(_, gens)| {
                                    gens.into_iter()
                                        .map(|g| GeneratorOut {
                                            order: g.order.map(|o| o.to_string()),
                                            chain: g
                                                .chain
                                                .into_iter()
                                                .map(|(c, x)| (x.to_string(), self.session.tuple(c).unwrap_or_default()))
                                                .collect(),
                                        })
                                        .collect()
                                })
                            } else {
                                None
                            };
                            nonzero.push(EntryOut { l, k, group: group_out(group), generators });
                        }
                        if k > 0 && l >= r {
                            if let Some(image) = backend.differential(r, l, k).map_err(overflow)? {
                                if !image.is_zero() {
                                    differentials.push(DifferentialOut { from: (l, k), to: (l - r, k - 1), image: group_out(&image) });
                                }
                            }
                        }
                    }
                    row.push(entry.as_ref().map(group_out));
                }
                table.push(row);
            }
            pages.push(PageOut { r, table, nonzero, differentials });
        }
        #[derive(Serialize)]
        struct Out {
            bars: Vec<OutBar>,
            summary: String,
            mpss: Mpss,
        }
        #[derive(Serialize)]
        struct Mpss {
            pages: Vec<PageOut>,
            degenerates_at: Option<usize>,
            modulus: u32,
            l_max: usize,
            n_tuples: usize,
            tuple_counts: Vec<usize>,
            generators: bool,
        }
        let n = self.n;
        Out {
            bars: vec![],
            summary: format!(
                "The magnitude-path spectral sequence of {n} nodes and {} edges{}, tuples up to length {l_max} ({n_tuples} of them), over {}",
                self.n_edges,
                if self.weighted { " (lengths: the weights)" } else { "" },
                self.modulus.map_or("Z".to_string(), |p| format!("Z/{p}"))
            ),
            mpss: Mpss {
                degenerates_at: backend.degenerates_at(),
                pages,
                modulus: self.modulus.unwrap_or(0) as u32,
                l_max,
                n_tuples,
                tuple_counts: counts,
                generators: with_generators,
            },
        }
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|e| err(e.to_string()))
    }

    /// The longest length listed so far (0 if none).
    pub fn listed(&self) -> usize {
        self.session.listed().unwrap_or(0)
    }
}

/// The digraph for [`magnitude`] and [`mpss`], with its number of edges (self-loops dropped): every edge of length 1,
/// or, if `weighted`, of its weight, which must be a positive integer (sums of lengths must be exact).
fn magnitude_graph(
    n: u32,
    sources: &[u32],
    targets: &[u32],
    weights: &[f64],
    weighted: bool,
) -> Result<(phlite_networks::magnitude::MagnitudeGraph, usize), JsError> {
    use phlite_networks::magnitude::MagnitudeGraph;
    if sources.len() != targets.len() || (weighted && weights.len() != sources.len()) {
        return Err(err("sources, targets and weights must have the same length"));
    }
    let mut edges = vec![];
    for (i, (&s, &t)) in sources.iter().zip(targets).enumerate() {
        if s >= n || t >= n {
            return Err(err(format!("Edge {s} → {t} has a node out of range")));
        }
        let length = if weighted {
            let w = weights[i];
            if !(w >= 1.0 && w.fract() == 0.0 && w <= f64::from(u16::MAX)) {
                return Err(err(format!(
                    "Edge {s} → {t} has weight {w}; as lengths, weights must be positive integers (at most {})",
                    u16::MAX
                )));
            }
            w as u32
        } else {
            1
        };
        if s != t {
            edges.push((s, t, length));
        }
    }
    let graph = if weighted {
        MagnitudeGraph::weighted(n as usize, &edges)
    } else {
        MagnitudeGraph::new(n as usize, &edges.iter().map(|&(s, t, _)| (s, t)).collect::<Vec<_>>())
    };
    Ok((graph, edges.len()))
}

/// Magnitude homology, for [`magnitude`]: `ranks[l][k]` (`null` where an integral Smith form was too large) and, over
/// the integers, `torsion` as `[k, l, orders]`.
#[derive(Serialize)]
struct MagnitudeTable {
    ranks: Vec<Vec<Option<usize>>>,
    torsion: Vec<(usize, usize, Vec<String>)>,
    integral: bool,
}

/// Magnitude homology of a digraph (`phlite_networks::magnitude`, Hepworth and Willerton): the ranks of `MH_{k,l}` for
/// lengths up to `l_max`, over Z/2 or (`integral`) the integers, with its torsion. Edge lengths are 1, or
/// (`weighted`) the weights, which must then be positive integers ([`magnitude_graph`]). Returned as a barcode with
/// no bars, a `summary` and a `magnitude` table.
#[wasm_bindgen]
pub fn magnitude(
    n: u32,
    sources: &[u32],
    targets: &[u32],
    weights: &[f64],
    weighted: bool,
    l_max: usize,
    integral: bool,
) -> Result<JsValue, JsError> {
    use phlite_networks::magnitude::{magnitude_integral, magnitude_ranks, total_ranks, MagnitudeQuery};
    let (graph, n_edges) = magnitude_graph(n, sources, targets, weights, weighted)?;
    let query = MagnitudeQuery { l_max, k_max: None, pairs: None };
    let parallel = rayon::current_num_threads() > 1;
    let table = if integral {
        let pairs = magnitude_integral(&graph, &query, parallel);
        let mut ranks: Vec<Vec<Option<usize>>> = (0..=l_max).map(|l| vec![Some(0); l + 1]).collect();
        let mut torsion: std::collections::BTreeMap<(usize, usize), Vec<String>> = Default::default();
        for pair in &pairs {
            for (l, row) in pair.groups.iter().enumerate() {
                for (k, group) in row.iter().enumerate() {
                    match group {
                        None => ranks[l][k] = None,
                        Some((rank, orders)) => {
                            if let Some(r) = &mut ranks[l][k] {
                                *r += rank;
                            }
                            if !orders.is_empty() {
                                torsion.entry((k, l)).or_default().extend(orders.iter().map(u128::to_string));
                            }
                        }
                    }
                }
            }
        }
        MagnitudeTable { ranks, torsion: torsion.into_iter().map(|((k, l), o)| (k, l, o)).collect(), integral }
    } else {
        let pairs = magnitude_ranks(&graph, &query, &[2], parallel);
        let ranks = total_ranks(&pairs, 0, l_max, None).into_iter().map(|row| row.into_iter().map(Some).collect()).collect();
        MagnitudeTable { ranks, torsion: vec![], integral }
    };
    #[derive(Serialize)]
    struct Out {
        bars: Vec<OutBar>,
        summary: String,
        magnitude: MagnitudeTable,
    }
    Out {
        bars: vec![],
        summary: format!(
            "Magnitude homology of {n} nodes and {n_edges} edges{}, lengths 0–{l_max}, over {}",
            if weighted { " (lengths: the weights)" } else { "" },
            if integral { "the integers" } else { "Z/2" }
        ),
        magnitude: table,
    }
    .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
    .map_err(|e| err(e.to_string()))
}

/// A filtration of the binary image `pixels > 0.5` (`width` × `height`, row by row), as giotto-tda's
/// (`phlite_images::filtrations`): `kind` is `"height"` (along the diagonal), `"radial"` (from the centre),
/// `"dilation"`, `"erosion"`, `"signed_distance"` or `"density"` (radius 3). Unreached pixels enter last.
#[wasm_bindgen]
pub fn binary_filtration(pixels: &[f64], width: usize, height: usize, kind: &str) -> Result<Vec<f64>, JsError> {
    use phlite_images::filtrations as f;
    if pixels.len() != width * height {
        return Err(err("The image size doesn't match its pixels"));
    }
    let image: Vec<bool> = pixels.iter().map(|&v| v > 0.5).collect();
    let shape = [height, width];
    let mut out = match kind {
        "height" => f::height(&image, &shape, &[1.0, 1.0]).map_err(|e| err(e.to_string()))?,
        "radial" => f::radial(&image, &shape, &[(height as f64 - 1.0) / 2.0, (width as f64 - 1.0) / 2.0], f64::INFINITY, f::Metric::Euclidean)
            .map_err(|e| err(e.to_string()))?,
        "dilation" => f::dilation(&image, &shape, None),
        "erosion" => f::erosion(&image, &shape, None),
        "signed_distance" => f::signed_distance(&image, &shape, None),
        "density" => f::density(&image, &shape, 3.0, f::Metric::Euclidean),
        other => return Err(err(format!("Unknown filtration {other:?}"))),
    };
    f::unreached_last(&mut out);
    Ok(out)
}

fn not_nan(x: f64) -> Result<NotNan<f64>, JsError> {
    NotNan::new(x).map_err(|_| err("NaN in the input"))
}

// ---- GrPPH ----

/// The edges `sources[i] → targets[i]` of weight `weights[i]`, checked.
fn read_edges(
    n_vertices: u32,
    sources: &[u32],
    targets: &[u32],
    weights: &[f64],
) -> Result<Vec<(u32, u32, f64)>, JsError> {
    if sources.len() != targets.len() || sources.len() != weights.len() {
        return Err(err(
            "sources, targets and weights must have the same length",
        ));
    }
    if n_vertices > u16::MAX as u32 {
        return Err(err("Too many nodes"));
    }
    let mut edges = Vec::with_capacity(sources.len());
    for ((&s, &t), &w) in sources.iter().zip(targets).zip(weights) {
        if s >= n_vertices || t >= n_vertices {
            return Err(err(format!("Edge {s} → {t} has a node out of range")));
        }
        if s == t {
            return Err(err(format!("Self-loop at node {s}")));
        }
        if w.is_nan() || w < 0.0 {
            return Err(err(format!(
                "Edge {s} → {t} has weight {w}; weights must be non-negative"
            )));
        }
        edges.push((s, t, w));
    }
    Ok(edges)
}

/// Grounded persistent path homology (or, not `grounded`, persistent path homology) of a weighted digraph with
/// `n_vertices` nodes and edges `sources[i] → targets[i]` of weight `weights[i]`.
#[wasm_bindgen]
pub fn grpph(
    n_vertices: u32,
    sources: &[u32],
    targets: &[u32],
    weights: &[f64],
    grounded: bool,
    options: JsValue,
) -> Result<JsValue, JsError> {
    let config = Config::resolve(options, GRPPH_DEFAULTS)?;
    let edges = read_edges(n_vertices, sources, targets, weights)?;
    let filtration = phlite_networks::grpph::build_filtration(n_vertices, &edges).map_err(err)?;
    let drawn = FiltrationEdges::from_unsorted(
        filtration
            .iter()
            .enumerate()
            .flat_map(|(a, row)| {
                row.iter()
                    .enumerate()
                    .filter(move |&(b, _)| a != b)
                    .filter_map(move |(b, d)| d.map(|d| (a as u32, b as u32, d.into_inner())))
            })
            .collect(),
        None,
    );
    let edge_set = if grounded {
        phlite_networks::grpph::build_edge_set(&edges)
    } else {
        phlite_networks::grpph::coboundary::DigraphEdgeSet::default()
    };

    struct V<'a> {
        filtration: &'a phlite_networks::grpph::coboundary::VecDigraphFiltration,
        edge_set: &'a phlite_networks::grpph::coboundary::DigraphEdgeSet,
        n: u16,
        method: Method,
        representatives: bool,
    }
    impl Visitor for V<'_> {
        type Output = Vec<phlite_networks::grpph::GrPPHBar>;
        fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
            phlite_networks::grpph::grpph_barcode(
                self.filtration,
                self.edge_set,
                self.n,
                self.method,
                algorithm,
                self.representatives,
            )
        }
    }
    let bars = config.run(V {
        filtration: &filtration,
        edge_set: &edge_set,
        n: n_vertices as u16,
        method: config.method,
        representatives: config.representatives,
    });
    use phlite_networks::grpph::coboundary::{PathHom2Cell, PathHomCell};
    let bars = translate::<_, Z2>(
        bars,
        |c: PathHomCell| c.dimension(),
        |c| match c {
            PathHomCell::Node(a) => vec![a as u32],
            PathHomCell::Edge(a, b) => vec![a as u32, b as u32],
            PathHomCell::TwoCell(PathHom2Cell::DoubleEdge(a, b)) => {
                vec![a as u32, b as u32, a as u32]
            }
            PathHomCell::TwoCell(PathHom2Cell::DirectedTriangle(a, b, c)) => {
                vec![a as u32, b as u32, c as u32]
            }
            PathHomCell::TwoCell(PathHom2Cell::LongSquare(a, b, c, d)) => {
                vec![a as u32, b as u32, c as u32, d as u32]
            }
        },
        |v| v,
    );
    to_js(Barcode {
        bars,
        summary: format!(
            "{n_vertices} nodes, {} edges, dimensions 0–1, {}; {}",
            edges.len(),
            if grounded { "grounded" } else { "not grounded" },
            describe(&config)
        ),
        edges: Some(drawn),
    })
}

// ---- Directed flag, ordered-tuple and Dowker complexes ----

/// Persistence of a complex of a weighted digraph (edges as for [`grpph`]), in dimensions `0..=max_dim`, cells given
/// by their nodes. `kind` is one of
/// * `"flag"`: the directed flag complex, each edge at its weight (flagser's);
/// * `"flag-sp"`: the directed flag complex, each pair at the length of the shortest path;
/// * `"grounded-flag"`: the directed flag complex grounded at the digraph's edges (dimensions 0 and 1);
/// * `"tuples"`: the ordered-tuple complex (directed Rips), each edge at its weight;
/// * `"dowker-sink"`, `"dowker-source"`: the Dowker sink or source complex;
/// * `"pph"`: persistent path homology (Chowdhury and Mémoli), by `phlite_networks::pph` (cells are regular paths).
///
/// With `shortest_path`, each pair `a → b` enters at the length of the shortest path from `a` to `b` rather than with
/// the edge's weight (as `filtration='shortest_path'` in Python; the grounded flag complex always does).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn network(
    kind: &str,
    shortest_path: bool,
    n_vertices: u32,
    sources: &[u32],
    targets: &[u32],
    weights: &[f64],
    max_dim: usize,
    options: JsValue,
) -> Result<JsValue, JsError> {
    use phlite_networks::digraph::{Digraph, Distances};
    let config = Config::resolve(options, NETWORK_DEFAULTS)?;
    let edges = read_edges(n_vertices, sources, targets, weights)?;
    let distances = if shortest_path { Distances::ShortestPath } else { Distances::Weight };
    let (bars, sizes, drawn) = match kind {
        "pph" => pph_bars(n_vertices, &edges, shortest_path, max_dim, &config)?,
        _ => {
            // The digraph the complex is built on, and its edges to draw
            let graph = if kind == "grounded-flag" {
                Digraph::shortest_paths(n_vertices, &edges)
            } else {
                Digraph::with_distances(n_vertices, &edges, distances)
            }
            .map_err(err)?;
            let drawn = FiltrationEdges::from_unsorted(
                graph.edges().map(|(a, b, w)| (a, b, w.into_inner())).collect(),
                None,
            );
            let (bars, sizes) = network_bars(kind, &edges, graph, max_dim, &config)?;
            (bars, sizes, drawn)
        }
    };
    to_js(Barcode {
        bars,
        summary: format!(
            "{n_vertices} nodes, {} edges, {sizes}{}; {}",
            edges.len(),
            if shortest_path || kind == "grounded-flag" { ", shortest-path filtration" } else { "" },
            describe(&config)
        ),
        edges: Some(drawn),
    })
}

/// The barcode of a lazy complex of a digraph (every kind of [`network`] but PPH).
fn network_bars(
    kind: &str,
    edges: &[(u32, u32, f64)],
    graph: phlite_networks::digraph::Digraph,
    max_dim: usize,
    config: &Config,
) -> Result<(Vec<OutBar>, String), JsError> {
    use phlite_networks::{
        dowker::{DowkerComplex, Side},
        flag::{FlagComplex, Kind as FlagKind},
    };
    Ok(match kind {
        "flag" => lazy_bars(&FlagComplex::new(FlagKind::DirectedFlag, graph), max_dim, config)?,
        "grounded-flag" => {
            let base = edges.iter().map(|&(a, b, _)| (a, b));
            let complex = FlagComplex::grounded(FlagKind::DirectedFlag, graph, base).map_err(err)?;
            lazy_bars(&complex, max_dim.min(1), config)?
        }
        "tuples" => lazy_bars(&FlagComplex::new(FlagKind::OrderedTuples, graph), max_dim, config)?,
        "dowker-sink" => lazy_bars(&DowkerComplex::new(&graph, Side::Sink), max_dim, config)?,
        "dowker-source" => lazy_bars(&DowkerComplex::new(&graph, Side::Source), max_dim, config)?,
        other => return Err(err(format!("Unknown network complex {other:?}"))),
    })
}

/// Persistent path homology in dimensions `0..=max_dim`, cells as their vertices.
fn pph_bars(
    n_vertices: u32,
    edges: &[(u32, u32, f64)],
    shortest_path: bool,
    max_dim: usize,
    config: &Config,
) -> Result<(Vec<OutBar>, String, FiltrationEdges), JsError> {
    use phlite_networks::pph::{pph_barcode_with, Network, PPHBar};
    let edges: Vec<(u16, u16, f64)> = if shortest_path {
        // Every pair joined by a path, at the length of the shortest one
        phlite_networks::grpph::build_filtration(n_vertices, edges)
            .map_err(err)?
            .iter()
            .enumerate()
            .flat_map(|(a, row)| {
                row.iter()
                    .enumerate()
                    .filter_map(move |(b, d)| d.map(|d| (a as u16, b as u16, d.into_inner())))
            })
            .collect()
    } else {
        edges.iter().map(|&(a, b, w)| (a as u16, b as u16, w)).collect()
    };
    let network = Network::from_edges(n_vertices as u16, &edges).map_err(err)?;
    let n = n_vertices as u16;
    let drawn = FiltrationEdges::from_unsorted(
        (0..n)
            .flat_map(|a| (0..n).filter(move |&b| b != a).map(move |b| (a, b)))
            .filter_map(|(a, b)| network.edge_time(a, b).map(|t| (a as u32, b as u32, t.into_inner())))
            .collect(),
        None,
    );
    if max_dim >= network.max_dimension() {
        return Err(err(format!(
            "Too many nodes ({n_vertices}) for paths of dimension {}",
            max_dim + 1
        )));
    }
    struct V<'a> {
        network: &'a Network,
        max_dim: usize,
        method: Method,
        representatives: bool,
        parallel_setup: bool,
    }
    impl Visitor for V<'_> {
        type Output = Vec<PPHBar<Z2>>;
        fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
            pph_barcode_with(
                self.network,
                self.max_dim,
                self.method,
                algorithm,
                self.representatives,
                self.parallel_setup,
            )
        }
    }
    let bars = config.run(V {
        network: &network,
        max_dim,
        method: config.method,
        representatives: config.representatives,
        parallel_setup: config.parallel_setup,
    });
    let bars = translate::<_, Z2>(
        bars,
        |p| p.dimension(),
        |p| network.vertices(p).into_iter().map(u32::from).collect(),
        |v| v,
    );
    Ok((bars, format!("dimensions 0–{max_dim}, regular paths"), drawn))
}

/// The barcode of a lazy complex in dimensions `0..=max_dim`, cells as their vertices.
fn lazy_bars<K: phlite_networks::lazy::LazyComplex>(
    complex: &K,
    max_dim: usize,
    config: &Config,
) -> Result<(Vec<OutBar>, String), JsError> {
    use phlite_networks::lazy::{barcode_with, fits};
    if !fits(complex, max_dim) {
        return Err(err(format!(
            "Too many nodes ({}) for simplices of dimension {}",
            complex.n_vertices(),
            max_dim + 1
        )));
    }
    struct V<'a, K> {
        complex: &'a K,
        max_dim: usize,
        method: Method,
        representatives: bool,
        parallel_setup: bool,
        union_find: bool,
    }
    impl<K: phlite_networks::lazy::LazyComplex> Visitor for V<'_, K> {
        type Output = Vec<Bar<phlite_networks::simplex::Simplex, NotNan<f64>, Z2>>;
        fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
            barcode_with(
                self.complex,
                self.max_dim,
                self.method,
                algorithm,
                self.representatives,
                self.parallel_setup,
                self.union_find,
            )
        }
    }
    let bars = config.run(V {
        complex,
        union_find: config.union_find,
        max_dim,
        method: config.method,
        representatives: config.representatives,
        parallel_setup: config.parallel_setup,
    });
    let codec = complex.codec();
    let bars = translate::<_, Z2>(
        bars,
        |s| s.dimension(),
        |s| codec.vertices(s).to_vec(),
        |v| v,
    );
    Ok((bars, format!("dimensions 0–{max_dim}")))
}

// ---- Undirected graphs ----

/// Persistence of the flag complex of the undirected graph with the edges `sources[i] - targets[i]` of weight
/// `weights[i]` (either way round: an edge given both ways keeps its smaller weight), in dimensions `0..=max_dim`.
/// `kind` is `"flag"` (each clique at its heaviest edge) or `"flag-sp"` (shortest paths: Rips of the graph's metric).
///
/// As `phlite.networks.flag`: by weight, the complex is listed and reduced explicitly (with `phlite.complexes`'
/// defaults); shortest paths use Rips' machinery (with its defaults).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn graph(
    kind: &str,
    n_vertices: u32,
    sources: &[u32],
    targets: &[u32],
    weights: &[f64],
    max_dim: usize,
    options: JsValue,
) -> Result<JsValue, JsError> {
    use phlite_networks::undirected::{cliques_within, explicit_flag_barcode, flag_barcode, Graph};
    use phlite_clouds::rips::Distances;
    let edges = read_edges(n_vertices, sources, targets, weights)?;
    let n = n_vertices as usize;
    let graph = match kind {
        "flag" => Graph::new(n_vertices, &edges, None),
        "flag-sp" => Graph::shortest_paths(n_vertices, &edges, None),
        other => return Err(err(format!("Unknown graph complex {other:?}"))),
    }
    .map_err(err)?;
    // The edges to draw: every edge of the graph (with its value), both ways round
    let drawn = FiltrationEdges::from_unsorted(
        (0..n)
            .flat_map(|u| graph.neighbours(u, 0).map(move |v| (u, v)).collect::<Vec<_>>())
            .map(|(u, v)| (u as u32, v as u32, graph.distance(u, v).into_inner()))
            .collect(),
        None,
    );
    let top = max_dim + 1;
    let simplices = if kind == "flag-sp" {
        None
    } else {
        cliques_within(&graph, top, graph.enclosing_radius(), 1_000_000)
    };
    let (bars, how) = match simplices {
        Some(simplices) => {
            let config = Config::resolve(options, COMPLEX_DEFAULTS)?;
            struct V<'a> {
                simplices: &'a [(NotNan<f64>, Vec<u32>)],
                max_dim: usize,
                method: Method,
                representatives: bool,
            }
            impl Visitor for V<'_> {
                type Output = Vec<Bar<Vec<u32>, NotNan<f64>, Z2>>;
                fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
                    explicit_flag_barcode(self.simplices, self.max_dim, self.method, algorithm, self.representatives)
                }
            }
            let bars = config.run(V {
                simplices: &simplices,
                max_dim,
                method: config.method,
                representatives: config.representatives,
            });
            // (Not `translate`, which needs cells that are Copy: these are lists of nodes)
            let out = bars
                .into_iter()
                .filter(|bar| bar.death.as_ref().is_none_or(|(_, d)| *d != bar.birth_value))
                .map(|bar| OutBar {
                    dim: bar.birth.len() - 1,
                    birth: bar.birth_value.into_inner(),
                    death: bar.death.as_ref().map(|(_, d)| d.into_inner()),
                    birth_cell: bar.birth.clone(),
                    death_cell: bar.death.as_ref().map(|(c, _)| c.clone()),
                    rep: bar.representative.map(|rep| rep.into_iter().map(|(_, c)| (1, c)).collect()),
                    kind: None,
                })
                .collect();
            (out, format!("{} simplices listed; {}", simplices.len(), describe(&config)))
        }
        None => {
            let config = Config::resolve(options, RIPS_DEFAULTS)?;
            if !phlite_clouds::rips::RipsIndex::<u64>::fits(n, max_dim + 1) {
                return Err(err(format!("Too many nodes ({n}) for simplices of dimension {}", max_dim + 1)));
            }
            struct V<'a> {
                graph: &'a Graph,
                max_dim: usize,
                method: Method,
                representatives: bool,
                union_find: bool,
                parallel_setup: bool,
            }
            impl Visitor for V<'_> {
                type Output = Vec<phlite_clouds::rips::RipsBar<u64>>;
                fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
                    flag_barcode(
                        self.graph,
                        self.max_dim,
                        phlite::values::INFINITY,
                        self.method,
                        algorithm,
                        self.representatives,
                        self.union_find,
                        self.parallel_setup,
                        true,
                    )
                }
            }
            let bars = config.run(V {
                graph: &graph,
                max_dim,
                method: config.method,
                representatives: config.representatives,
                union_find: config.union_find,
                parallel_setup: config.parallel_setup,
            });
            let bars = translate::<_, Z2>(
                bars,
                |s| s.dimension(n),
                |s| s.vertices(n).iter().map(|&v| v as u32).collect(),
                |v| v,
            );
            (bars, format!("by Rips' machinery; {}", describe(&config)))
        }
    };
    to_js(Barcode {
        bars,
        summary: format!(
            "{n_vertices} nodes, {} edges as undirected, dimensions 0–{max_dim}, {}, {how}",
            graph.n_edges(),
            if kind == "flag" { "flag complex by weight" } else { "shortest paths" }
        ),
        edges: Some(drawn),
    })
}

// ---- Explicit complexes ----

/// The barcode of `chain` filtered by `values` (with `NaN` for a value to fill in from the cell's faces).
/// The barcode of a filtered complex with whichever algorithm `config` chose.
fn complex_barcode<CF: IntField + Send + Sync + 'static>(
    complex: &Complex<CF>,
    max_dim: Option<usize>,
    config: &Config,
) -> Vec<Bar<phlite_complexes::complex::Cell, NotNan<f64>, CF>> {
    struct V<'a, CF> {
        complex: &'a Complex<CF>,
        max_dim: Option<usize>,
        method: Method,
        representatives: bool,
    }
    impl<CF: IntField + Send + Sync + 'static> Visitor for V<'_, CF> {
        type Output = Vec<Bar<phlite_complexes::complex::Cell, NotNan<f64>, CF>>;
        fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
            self.complex
                .barcode(self.max_dim, self.method, algorithm, self.representatives)
        }
    }
    config.run(V {
        complex,
        max_dim,
        method: config.method,
        representatives: config.representatives,
    })
}

fn complex_bars<CF: IntField + Send + Sync + 'static>(
    raw: RawChain,
    values: Option<Vec<f64>>,
    max_dim: Option<usize>,
    extended: bool,
    config: &Config,
) -> Result<(Vec<OutBar>, String), JsError> {
    let chain = Chain::<CF>::from_raw(raw).map_err(|e| err(e.to_string()))?;
    let values = match values {
        None => None,
        Some(values) => Some(
            chain
                .extend(
                    values
                        .into_iter()
                        .map(|v| (!v.is_nan()).then_some(v))
                        .collect(),
                )
                .map_err(|e| err(e.to_string()))?,
        ),
    };
    let complex = chain.filter(values).map_err(|e| err(e.to_string()))?;
    if extended {
        // Extended persistence (going back down by the least value of each cell and its faces): bars with a kind
        struct V<'a, CF> {
            complex: &'a Complex<CF>,
            method: Method,
        }
        impl<CF: IntField + Send + Sync + 'static> Visitor for V<'_, CF> {
            type Output = Vec<phlite::extended::ExtendedBar<phlite_complexes::complex::Cell, f64>>;
            fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
                phlite_complexes::extended::extended_persistence(self.complex, self.method, algorithm)
            }
        }
        let bars = config
            .run(V { complex: &complex, method: config.method })
            .into_iter()
            .map(|bar| OutBar {
                dim: bar.dimension,
                birth: bar.birth,
                death: Some(bar.death),
                birth_cell: vec![bar.birth_cell.0],
                death_cell: Some(vec![bar.death_cell.0]),
                rep: None,
                kind: Some(bar.kind.name()),
            })
            .collect();
        let summary = format!("{} cells, extended persistence", complex.n_cells());
        return Ok((bars, summary));
    }
    let bars = complex_barcode(&complex, max_dim, config);
    let bars = translate(bars, |c| complex.dimension(c), |c| vec![c.0], |v| v);
    let summary = format!(
        "{} cells, {} boundary entries",
        complex.n_cells(),
        complex.n_entries()
    );
    Ok((bars, summary))
}

/// Persistence of an explicit chain complex.
///
/// * Cell `j` has dimension `dimensions[j]` and boundary `Σ coefficients[k] · indices[k]` over
///   `k in indptr[j]..indptr[j + 1]` (`coefficients` may be empty for all ones).
/// * `values`: a filtration value for every cell (`NaN` to take the largest of its faces' values), or empty to use
///   the order of the cells.
/// * `modulus`: 2, 3, 5 or 7.
/// * `max_dim`: the top dimension of homology, or `undefined` for every dimension.
/// * `extended`: extended persistence instead (going up through the filtration, then back down by the least value
///   of each cell and its faces; bars come with a `kind`).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn complex(
    dimensions: &[u32],
    indptr: &[u32],
    indices: &[u32],
    coefficients: &[i32],
    values: &[f64],
    modulus: u32,
    max_dim: Option<usize>,
    extended: bool,
    options: JsValue,
) -> Result<JsValue, JsError> {
    let config = Config::resolve(options, COMPLEX_DEFAULTS)?;
    let raw = RawChain {
        dimensions: dimensions.iter().map(|&d| d as i64).collect(),
        indptr: indptr.iter().map(|&i| i as i64).collect(),
        indices: indices.iter().map(|&i| i as i64).collect(),
        coefficients: (!coefficients.is_empty())
            .then(|| coefficients.iter().map(|&c| c as i64).collect()),
    };
    let values = (!values.is_empty()).then(|| values.to_vec());
    let (bars, sizes) = match modulus {
        2 => complex_bars::<Z2>(raw, values, max_dim, extended, &config)?,
        3 => complex_bars::<Z3>(raw, values, max_dim, extended, &config)?,
        5 => complex_bars::<Z5>(raw, values, max_dim, extended, &config)?,
        7 => complex_bars::<Z7>(raw, values, max_dim, extended, &config)?,
        0 if !extended => return integral_complex(raw, values, max_dim),
        0 => return Err(err("Extended persistence is over a field: choose Z/p")),
        other => {
            return Err(err(format!(
                "Unsupported modulus {other}; use 0 (the integers), 2, 3, 5 or 7"
            )))
        }
    };
    to_js(Barcode {
        bars,
        summary: format!("{sizes}, over Z/{modulus}; {}", describe(&config)),
        edges: None,
    })
}

/// Persistence over the integers (`phlite::integral_persistence`): the barcode over Q, with the primes whose barcode
/// over `F_p` differs from it (the primes of the torsion) named in the summary.
fn integral_complex(raw: RawChain, values: Option<Vec<f64>>, max_dim: Option<usize>) -> Result<JsValue, JsError> {
    use phlite_complexes::field::Integer;
    let chain = Chain::<Integer>::from_raw(raw).map_err(|e| err(e.to_string()))?;
    let values = match values {
        None => None,
        Some(values) => Some(
            chain
                .extend(values.into_iter().map(|v| (!v.is_nan()).then_some(v)).collect())
                .map_err(|e| err(e.to_string()))?,
        ),
    };
    let complex = chain.filter(values).map_err(|e| err(e.to_string()))?;
    let filtered = complex.integral();
    let result = phlite::integral_persistence::integral_persistence(&filtered.boundary, &filtered.degree)
        .map_err(|e| err(e.to_string()))?;
    let at = |rank: usize| complex.at_rank(phlite_complexes::complex::Cell(rank as u32));
    let bars: Vec<OutBar> = result
        .rational
        .iter()
        .filter_map(|&(b, d)| {
            let (cell, birth, dim) = at(b);
            let death = d.map(at);
            if max_dim.is_some_and(|m| dim > m) || death.is_some_and(|(_, v, _)| v == birth) {
                return None;
            }
            Some(OutBar {
                dim,
                birth,
                death: death.map(|(_, v, _)| v),
                birth_cell: vec![cell.0],
                death_cell: death.map(|(c, _, _)| vec![c.0]),
                rep: None,
                kind: None,
            })
        })
        .collect();
    let primes: Vec<String> = result.torsion.iter().map(|(p, _)| p.to_string()).collect();
    let torsion = if primes.is_empty() {
        "no torsion: the barcode is the same over every field".to_string()
    } else {
        format!("torsion: the barcode over Z/p differs for p = {}", primes.join(", "))
    };
    to_js(Barcode {
        bars,
        summary: format!(
            "{} cells, over the integers: the barcode over Q (no representatives); {torsion}",
            complex.n_cells()
        ),
        edges: None,
    })
}

// ---- Alpha and Delaunay–Čech ----

/// Alpha (or, with `cech`, Delaunay–Čech) persistence of points in the plane or in space (`coords` row by row, with
/// `point_dim` 2 or 3 coordinates each), by `phlite_clouds::alpha`: the exact Delaunay triangulation filtered by
/// radii (not squared radii). Cells are given by their vertices (input point indices); repeated points are merged into
/// the first.
#[wasm_bindgen]
pub fn delaunay(coords: &[f64], point_dim: usize, cech: bool, options: JsValue) -> Result<JsValue, JsError> {
    use phlite_clouds::alpha::{filtered_delaunay, vertices, DelaunayFiltration};
    let config = Config::resolve(options, COMPLEX_DEFAULTS)?;
    if !(point_dim == 2 || point_dim == 3) || !coords.len().is_multiple_of(point_dim) {
        return Err(err("Alpha and Delaunay–Čech persistence need points in the plane or in space"));
    }
    let n = coords.len() / point_dim;
    let points: Vec<Vec<f64>> = coords.chunks(point_dim).map(|p| p.to_vec()).collect();
    let filtration = if cech { DelaunayFiltration::DelaunayCech } else { DelaunayFiltration::Alpha };
    let complex = filtered_delaunay(&points, filtration).map_err(err)?;
    let max_dim = point_dim - 1;
    let filtered = complex.filtered(false);
    let bars = complex_barcode(&filtered, Some(max_dim), &config);
    let bars = translate(
        bars,
        |c| complex.cell(c).0,
        |c| vertices(complex.cell(c).1).to_vec(),
        |v| v,
    );
    to_js(Barcode {
        bars,
        summary: format!(
            "{n} points, Delaunay triangulation of {} cells, dimensions 0–{max_dim}, {} radii; {}",
            complex.n_simplices(),
            if cech { "Delaunay–Čech" } else { "alpha" },
            describe(&config)
        ),
        edges: None,
    })
}

// ---- Images ----

/// Persistence of a greyscale image (`pixels` row by row), by its cubical complex (`phlite_images::cubical`): with
/// `construction` `"T"`, pixels are squares (8-connected); with `"V"`, pixels are vertices (4-connected). With
/// `superlevel`, bright features come first (the filtration is by decreasing intensity, and the values returned are
/// intensities, so bars run downwards). Representatives and cells are doubled grid coordinates `[x, y]`: in the
/// T-construction pixel `(x, y)` is the square `[2x + 1, 2y + 1]`, in the V-construction the vertex `[2x, 2y]`.
#[wasm_bindgen]
pub fn image(
    pixels: &[f64],
    width: usize,
    height: usize,
    superlevel: bool,
    construction: &str,
    periodic: bool,
    options: JsValue,
) -> Result<JsValue, JsError> {
    use phlite_images::cubical::{filtration_barcode, Construction, CubicalComplex, Filtration};
    let config = Config::resolve(options, IMAGE_DEFAULTS)?;
    if width == 0 || height == 0 || pixels.len() != width * height {
        return Err(err("The image size doesn't match its pixels"));
    }
    let construction = match construction {
        "T" => Construction::T,
        "V" => Construction::V,
        other => return Err(err(format!("Unknown construction {other:?}"))),
    };
    let filtration = if superlevel { Filtration::Superlevel } else { Filtration::Sublevel };
    if periodic {
        // Both axes wrap round (a torus, so H₂ too): the explicit periodic complex, without representatives
        struct P<'a> {
            pixels: &'a [f64],
            shape: [usize; 2],
            construction: Construction,
            filtration: Filtration,
        }
        impl Visitor for P<'_> {
            type Output = Vec<phlite_images::cubical::periodic::PeriodicBar>;
            fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
                phlite_images::cubical::periodic::periodic_barcode(
                    self.pixels,
                    &self.shape,
                    &[true, true],
                    self.construction,
                    self.filtration,
                    2,
                    algorithm,
                )
            }
        }
        let bars = config.run(P { pixels, shape: [height, width], construction, filtration });
        let sign = if superlevel { -1.0 } else { 1.0 };
        let cell = |c: &(usize, Vec<u32>)| vec![c.1[1], c.1[0]];
        let bars = bars
            .into_iter()
            .filter(|bar| bar.death.as_ref().is_none_or(|(_, d)| *d != bar.birth_value))
            .map(|bar| OutBar {
                dim: bar.birth.0,
                birth: sign * bar.birth_value.into_inner(),
                death: bar.death.as_ref().map(|(_, d)| sign * d.into_inner()),
                birth_cell: cell(&bar.birth),
                death_cell: bar.death.as_ref().map(|(c, _)| cell(c)),
                rep: None,
                kind: None,
            })
            .collect();
        return to_js(Barcode {
            bars,
            summary: format!(
                "{width}×{height} image wrapped round (a torus, {}-construction), {} sets, dimensions 0–2; {}",
                if construction == Construction::T { "T" } else { "V" },
                if superlevel { "superlevel" } else { "sublevel" },
                describe(&config)
            ),
            edges: None,
        });
    }
    let complex = CubicalComplex::new(pixels.to_vec(), [height, width], construction, filtration)
        .map_err(|e| err(e.to_string()))?;
    struct V<'a> {
        complex: &'a CubicalComplex<2>,
        method: Method,
        representatives: bool,
        union_find: bool,
        parallel_setup: bool,
    }
    impl Visitor for V<'_> {
        type Output = Vec<phlite_images::cubical::CubicalBar>;
        fn visit<R: ColumnRepresentation>(self, algorithm: Algorithm<'_, R>) -> Self::Output {
            // In the sublevel filtration's values, so that classes born at +inf (never) are told from those born at
            // -inf (first, for superlevel sets)
            filtration_barcode(
                self.complex,
                1,
                self.method,
                algorithm,
                self.representatives,
                false,
                self.union_find,
                self.parallel_setup,
            )
        }
    }
    let bars = config.run(V {
        complex: &complex,
        method: config.method,
        representatives: config.representatives,
        union_find: config.union_find,
        parallel_setup: config.parallel_setup,
    });
    let sign = if superlevel { -1.0 } else { 1.0 };
    let bars = bars
        .into_iter()
        .filter(|bar| bar.birth_value.into_inner() != f64::INFINITY)
        .map(|mut bar| {
            if bar.death.is_some_and(|(_, d)| d.into_inner() == f64::INFINITY) {
                bar.death = None;
            }
            bar
        })
        .collect();
    let bars = translate::<_, Z2>(
        bars,
        |c| complex.dimension(c),
        |c| {
            let [row, column] = complex.coordinates(c);
            vec![column, row]
        },
        |v| sign * v,
    );
    to_js(Barcode {
        bars,
        summary: format!(
            "{width}×{height} image, {} cells ({}-construction), {} sets; {}",
            complex.n_cells(),
            if construction == Construction::T { "T" } else { "V" },
            if superlevel { "superlevel" } else { "sublevel" },
            describe(&config)
        ),
        edges: None,
    })
}
