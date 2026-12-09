//! The magnitude-path spectral sequence (MPSS) of a directed graph, over a field or the integers.
//!
//! The *reachability chain complex* `RC_*(G)` has a basis of the tuples `(x_0, ..., x_k)` with `x_i ≠ x_{i+1}` and a
//! directed path from each to the next, and differential `∂ = Σ_{i=0}^{k} (-1)^i ∂_i`, where `∂_i` deletes `x_i` (and
//! terms with equal neighbours are omitted). Deleting a vertex never makes a tuple longer, so the *length*
//! `d(x_0, x_1) + ... + d(x_{k-1}, x_k)` filters `RC_*(G)`; the spectral sequence of this filtration is the MPSS
//! (Hepworth and Willerton; Asao, *Magnitude homology and path homology*, 2023; Hepworth and Roff, *Bigraded path
//! homology and the magnitude-path spectral sequence*, 2024). Its pages, in the bigrading of magnitude homology,
//! `E^r_{k,l} = E^r_{l, k-l}` (degree `k`, length `l`):
//! * `E^0` is the magnitude chain complex, `E^1` magnitude homology [`MH_{k,l}`](crate::magnitude);
//! * `E^2` is bigraded path homology, whose diagonal `E^2_{k,k}` is the path homology of `G`;
//! * it converges (for graphs whose finite distances are bounded) to reachability homology.
//!
//! **How.** A spectral sequence of a filtered complex over a field is read off its persistence barcode
//! ([`phlite::spectral`]): a bar `[b, d)` of degree `k` gives a generator of `E^r_{k,b}` and of `E^r_{k+1,d}` for
//! every `r <= d - b`, an essential bar one of `E^r_{k,b}` for every `r`. The barcode is phlite's, of `F_{l_max} RC_*(G)` up to degree `k_max + 1`, so the entries with
//! `l + r <= l_max + 1` (and `k <= k_max`) are exact: a bar born at `l` and still alive at `l_max` has length at
//! least `l_max + 1 - l >= r` whatever happens later. The others are unknown, and given as `None`.
//!
//! The complex does not split over pairs of endpoints (deleting `x_0` or `x_k` changes them), so this lists every
//! tuple up to `l_max` and is for small graphs. Over the integers ([`mpss_integral`]) there is no barcode, and each
//! entry is computed exactly from lattices ([`phlite::integral`]), from its window of lengths shrunk first.
//!
//! **Raising the length.** [`Mpss`] keeps the tuples, the complex and the entries computed so far, so that a longer
//! length lists only the new tuples (all longer than the old ones, since a tuple of degree `k` has length at least
//! `k`), recomputes the barcode (milliseconds) and keeps every integral entry already computed; a shorter one is a
//! view of what is there.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use ordered_float::NotNan;
use phlite::barcode::{Algorithm, Method};
use phlite::integral::{ChainGenerator, Group, IntegralFiltered, Overflow, Ring};
use phlite::spectral::{BarcodeSpectral, LocalSpectral, SpectralBackend};
use phlite::reduction::Clearing;
use phlite::spectral::{spectral_pages, StepBar};
use phlite_complexes::complex::{Chain, RawChain};
use phlite_complexes::field::IntField;
use rayon::prelude::*;

use crate::magnitude::{enumerate_from, Buckets, MagnitudeGraph, MODULI, UNREACHABLE};

/// The pages of the MPSS: `pages[r - 1][l][k]` is the rank of `E^r_{k,l}` (degree `k`, length `l`) for
/// `r = 1, ..., r_max`, `l <= l_max` and `k <= min(l, k_max)`, or `None` if `F_{l_max}` doesn't determine it.
pub type Pages = Vec<Vec<Vec<Option<usize>>>>;

/// The bars of the length filtration of the reachability complex, as `(degree, birth, death)` (death `None` for a
/// bar still alive at `l_max`), over `CF`, of the tuples of length at most `l_max` and degree at most `k_max + 1`.
fn reachability_bars<CF: IntField>(graph: &MagnitudeGraph, l_max: usize, k_max: usize) -> Vec<(usize, usize, Option<usize>)> {
    let (raw, values, _) = reachability_complex(graph, l_max, k_max);
    bars_of::<CF>(raw, values, k_max + 1)
}

/// The bars of the reachability complex `raw` (with `values`), over `CF`, up to degree `k_top`.
fn bars_of<CF: IntField>(raw: RawChain, values: Vec<f64>, k_top: usize) -> Vec<(usize, usize, Option<usize>)> {
    let complex = Chain::<CF>::from_raw(raw)
        .and_then(|chain| chain.filter(Some(values)))
        .expect("the reachability complex, faces first and no longer than their cofaces");
    let algorithm = Algorithm::Clearing(Clearing::new().with_columns(phlite::columns::PivotColumns).store_r(true));
    let as_length = |v: NotNan<f64>| v.into_inner() as usize;
    complex
        .barcode(Some(k_top), Method::Cohomology, algorithm, false)
        .into_iter()
        .map(|bar| (complex.dimension(bar.birth), as_length(bar.birth_value), bar.death.map(|(_, d)| as_length(d))))
        .collect()
}

/// The reachability complex of `graph` up to length `l_max` and degree `k_max + 1`, with integer coefficients, faces
/// first, and each tuple's length as its value; and the tuples themselves, in the same order.
fn reachability_complex(graph: &MagnitudeGraph, l_max: usize, k_max: usize) -> (RawChain, Vec<f64>, Vec<Vec<u32>>) {
    let n = graph.n_vertices() as u32;
    let k_top = k_max + 1;
    let reach = vec![0u32; n as usize];
    // Every tuple, by source: [s] -> {(t, l, k): tuples}
    let by_source: Vec<Buckets> = (0..n)
        .into_par_iter()
        .map(|s| {
            let mut buckets = Buckets::new();
            buckets.entry((s, 0, 0)).or_default().push(s);
            if k_top > 0 {
                enumerate_from(graph, &[s], 0, l_max, k_top, &reach, &mut buckets);
            }
            buckets
        })
        .collect();
    // Number the cells by degree, then source, target and length, so that faces come first
    let mut first: HashMap<(u32, u32, usize, usize), usize> = HashMap::new();
    let mut keys: Vec<(usize, u32, u32, usize)> = by_source
        .iter()
        .enumerate()
        .flat_map(|(s, buckets)| buckets.keys().map(move |&(t, l, k)| (k, s as u32, t, l)))
        .collect();
    keys.sort_unstable();
    let mut n_cells = 0;
    for &(k, s, t, l) in &keys {
        first.insert((s, t, l, k), n_cells);
        n_cells += by_source[s as usize][&(t, l, k)].len() / (k + 1);
    }
    let length = |tuple: &[u32]| tuple.windows(2).map(|w| graph.distance(w[0], w[1]) as usize).sum::<usize>();
    let mut raw = RawChain {
        dimensions: Vec::with_capacity(n_cells),
        indptr: Vec::with_capacity(n_cells + 1),
        indices: vec![],
        coefficients: Some(vec![]),
    };
    raw.indptr.push(0);
    let mut values: Vec<f64> = Vec::with_capacity(n_cells);
    let mut cells: Vec<Vec<u32>> = Vec::with_capacity(n_cells);
    let mut face: Vec<u32> = Vec::with_capacity(k_top + 1);
    for &(k, s, t, l) in &keys {
        let tuples = &by_source[s as usize][&(t, l, k)];
        for tuple in tuples.chunks_exact(k + 1) {
            cells.push(tuple.to_vec());
            raw.dimensions.push(k as i64);
            values.push(l as f64);
            if k > 0 {
                for i in 0..=k {
                    // Omitted if the neighbours of x_i are equal
                    if i > 0 && i < k && tuple[i - 1] == tuple[i + 1] {
                        continue;
                    }
                    face.clear();
                    face.extend_from_slice(&tuple[..i]);
                    face.extend_from_slice(&tuple[i + 1..]);
                    let key = (face[0], face[k - 1], length(&face), k - 1);
                    let faces = &by_source[key.0 as usize][&(key.1, key.2, key.3)];
                    let (mut lo, mut hi) = (0, faces.len() / k);
                    while lo < hi {
                        let mid = (lo + hi) / 2;
                        if faces[mid * k..(mid + 1) * k] < face[..] {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    debug_assert_eq!(&faces[lo * k..(lo + 1) * k], &face[..]);
                    raw.indices.push((first[&key] + lo) as i64);
                    raw.coefficients.as_mut().expect("set").push(if i % 2 == 0 { 1 } else { -1 });
                }
            }
            raw.indptr.push(raw.indices.len() as i64);
        }
    }
    (raw, values, cells)
}

/// The pages `E^1, ..., E^{r_max}` of the MPSS of `graph` over `Z/modulus` (one of [`MODULI`]), for lengths up to
/// `l_max` and degrees up to `k_max` (default `l_max`); see the [module docs](self) and [`Pages`].
///
/// # Panics
/// If the modulus isn't one of [`MODULI`].
pub fn mpss_pages(graph: &MagnitudeGraph, l_max: usize, k_max: Option<usize>, r_max: usize, modulus: u64) -> Pages {
    use phlite::fields::{Z2, ZP};
    let k_max = k_max.unwrap_or(l_max).min(l_max);
    let bars = match modulus {
        2 => reachability_bars::<Z2>(graph, l_max, k_max),
        3 => reachability_bars::<ZP<3>>(graph, l_max, k_max),
        5 => reachability_bars::<ZP<5>>(graph, l_max, k_max),
        7 => reachability_bars::<ZP<7>>(graph, l_max, k_max),
        11 => reachability_bars::<ZP<11>>(graph, l_max, k_max),
        13 => reachability_bars::<ZP<13>>(graph, l_max, k_max),
        251 => reachability_bars::<ZP<251>>(graph, l_max, k_max),
        other => panic!("unsupported modulus {other}, expected one of {MODULI:?}"),
    };
    // Lengths are the steps (every length 0..=l_max is a value), and the filtration is cut after l_max
    let bars: Vec<StepBar> =
        bars.into_iter().map(|(degree, birth, death)| StepBar { degree, birth, death }).collect();
    let pages = spectral_pages(&bars, l_max + 1, k_max + 1, r_max, Some(l_max));
    // In the bigrading of magnitude homology: degrees up to min(l, k_max) at length l
    pages
        .into_iter()
        .map(|page| page.into_iter().enumerate().map(|(l, row)| row[..=k_max.min(l)].to_vec()).collect())
        .collect()
}

/// The integral pages of the MPSS: `pages[r - 1][l][k]` is the group `E^r_{k,l}` (degree `k`, length `l`) for
/// `r = 1, ..., r_max`, `l <= l_max` and `k <= min(l, k_max)`, or `None` if `F_{l_max}` doesn't determine it.
pub type IntegralPages = Vec<Vec<Vec<Option<Group>>>>;

/// The pages `E^1, ..., E^{r_max}` of the MPSS of `graph` over the integers, as [`mpss_pages`] over a field, by exact
/// lattice computations ([`phlite::integral`]), each entry from the tuples in its window of lengths
/// ([`LocalSpectral`]): dense, so for small graphs.
///
/// # Errors
/// If an entry outgrows `i128` (see [`phlite::integral`]).
pub fn mpss_integral(
    graph: &MagnitudeGraph,
    l_max: usize,
    k_max: Option<usize>,
    r_max: usize,
) -> Result<IntegralPages, Overflow> {
    let k_max = k_max.unwrap_or(l_max).min(l_max);
    let backend = integral_backend(graph, l_max, k_max);
    (1..=r_max)
        .map(|r| {
            (0..=l_max)
                .map(|l| {
                    (0..=k_max.min(l))
                        .map(|k| if l < backend.n_steps() { backend.entry(r, l, k) } else { Ok(known_empty(r, l, l_max)) })
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// An entry at a length no tuple has: zero, where the truncation determines it.
fn known_empty(r: usize, l: usize, l_max: usize) -> Option<Group> {
    (l + r <= l_max + 1).then(Group::default)
}

/// The reachability complex up to `l_max` and degree `k_max + 1` over Z, for [`LocalSpectral`].
fn integral_complex(graph: &MagnitudeGraph, l_max: usize, k_max: usize) -> IntegralFiltered {
    let (raw, values, _) = reachability_complex(graph, l_max, k_max);
    to_integral(&raw, &values)
}

fn to_integral(raw: &RawChain, values: &[f64]) -> IntegralFiltered {
    let coefficients = raw.coefficients.as_ref().expect("integer coefficients");
    IntegralFiltered {
        degree: raw.dimensions.iter().map(|&d| d as usize).collect(),
        step: values.iter().map(|&v| v as usize).collect(),
        boundary: raw
            .indptr
            .windows(2)
            .map(|w| (w[0] as usize..w[1] as usize).map(|i| (raw.indices[i] as usize, coefficients[i])).collect())
            .collect(),
    }
}

fn integral_backend(graph: &MagnitudeGraph, l_max: usize, k_max: usize) -> LocalSpectral<IntegralFiltered> {
    LocalSpectral::new(integral_complex(graph, l_max, k_max), k_max + 1, Some(l_max))
}

/// The MPSS of `graph` as a [`SpectralBackend`], for computing it a page (or an entry) at a time: over `Z/modulus`
/// (one of [`MODULI`]) from the barcode, or over the integers (`modulus` `None`) entry by entry, each from the tuples
/// in its window of lengths ([`LocalSpectral`]); generators either way (over a field, computed over `Z/p` the same
/// way when asked for), as chains of cells numbered as in the tuples returned alongside. Steps are lengths
/// `0..=l_max` and degrees `0..=k_max` (default `l_max`); entries needing tuples longer than `l_max` are `None`.
///
/// # Panics
/// If the modulus isn't one of [`MODULI`].
pub fn mpss_backend(
    graph: &MagnitudeGraph,
    l_max: usize,
    k_max: Option<usize>,
    modulus: Option<u64>,
) -> (Box<dyn SpectralBackend>, Vec<Vec<u32>>) {
    let session = Mpss::new(graph.clone(), Some(k_max.unwrap_or(l_max).min(l_max)), modulus);
    let view = session.view(l_max);
    (Box::new(view), session.tuples_from(0))
}

/// The MPSS of a digraph, listed up to a length that can be raised, reusing what is there: the tuples, the complex,
/// and every integral entry and differential computed so far (each is determined by the tuples up to some length, so
/// never changes). A handle: clones share the same session.
///
/// [`view`](Mpss::view) gives the spectral sequence up to any length, as a [`SpectralBackend`]: longer than listed
/// lists the new tuples first; shorter is free. Views stay valid as the session grows.
#[derive(Clone)]
pub struct Mpss {
    data: Arc<RwLock<Session>>,
}

/// What an [`Mpss`] keeps.
struct Session {
    graph: MagnitudeGraph,
    k_max: Option<usize>,
    /// `None` over the integers
    modulus: Option<u64>,
    /// Every tuple of length up to this is listed (`None`: none yet)
    listed: Option<usize>,
    tuples: Vec<Vec<u32>>,
    index: HashMap<Vec<u32>, usize>,
    /// Entries and generators over Z (or, over a field, generators over Z/p), from every tuple listed
    local: LocalSpectral<IntegralFiltered>,
    /// Over a field: the barcode of every tuple listed
    bars: Vec<StepBar>,
    /// Integral entries and differentials computed so far, by `(r, l, k)`
    entries: Mutex<HashMap<(usize, usize, usize), Group>>,
    differentials: Mutex<HashMap<(usize, usize, usize), Group>>,
}

impl Mpss {
    /// A session for `graph`, in degrees up to `k_max` (default: up to the length), over `Z/modulus` (one of
    /// [`MODULI`]) or the integers (`None`). Nothing is listed until a view asks for it.
    ///
    /// # Panics
    /// If the modulus isn't one of [`MODULI`].
    pub fn new(graph: MagnitudeGraph, k_max: Option<usize>, modulus: Option<u64>) -> Self {
        if let Some(m) = modulus {
            assert!(MODULI.contains(&m), "unsupported modulus {m}, expected one of {MODULI:?}");
        }
        let ring = modulus.map_or(Ring::Integers, Ring::Mod);
        let session = Session {
            graph,
            k_max,
            modulus,
            listed: None,
            tuples: vec![],
            index: HashMap::new(),
            local: LocalSpectral::new(IntegralFiltered::default(), 1, Some(0)).over(ring),
            bars: vec![],
            entries: Mutex::new(HashMap::new()),
            differentials: Mutex::new(HashMap::new()),
        };
        Self { data: Arc::new(RwLock::new(session)) }
    }

    /// The longest length listed so far (`None` if nothing is).
    pub fn listed(&self) -> Option<usize> {
        self.read().listed
    }

    /// How many tuples are listed.
    pub fn n_tuples(&self) -> usize {
        self.read().tuples.len()
    }

    /// Tuple `i` (cells are numbered in the order they were listed).
    pub fn tuple(&self, i: usize) -> Option<Vec<u32>> {
        self.read().tuples.get(i).cloned()
    }

    /// The tuples `from..` (to collect those a longer view added).
    pub fn tuples_from(&self, from: usize) -> Vec<Vec<u32>> {
        self.read().tuples.get(from..).map(<[_]>::to_vec).unwrap_or_default()
    }

    /// The cell of a tuple, if it is listed.
    pub fn cell_of(&self, tuple: &[u32]) -> Option<usize> {
        self.read().index.get(tuple).copied()
    }

    /// How many tuples there are of each length `0..=l_max`, listed or not (counting those not yet listed, without
    /// keeping them).
    pub fn tuple_counts(&self, l_max: usize) -> Vec<usize> {
        let session = self.read();
        let mut counts = vec![0; l_max + 1];
        let k_top = session.k_top(l_max);
        for buckets in session.enumerate(l_max, k_top) {
            for (&(_, l, k), tuples) in &buckets {
                counts[l] += tuples.len() / (k + 1);
            }
        }
        counts
    }

    /// The spectral sequence for lengths `0..=l_max` (listing tuples up to `l_max` first, if they aren't yet).
    pub fn view(&self, l_max: usize) -> MpssView {
        if self.listed().is_none_or(|listed| listed < l_max) {
            self.data.write().expect("not poisoned").list(l_max);
        }
        let session = self.read();
        let k_cap = session.k_cap(l_max);
        let barcode = session.modulus.map(|_| {
            // The barcode of F_{l_max}: bars born by l_max, those dying later still alive there
            let bars: Vec<StepBar> = session
                .bars
                .iter()
                .filter(|b| b.birth <= l_max && b.degree <= k_cap + 1)
                .map(|b| StepBar { death: b.death.filter(|&d| d <= l_max), ..*b })
                .collect();
            BarcodeSpectral::new(&bars, l_max + 1, k_cap + 1, Some(l_max))
        });
        MpssView { data: Arc::clone(&self.data), l_max, k_cap, barcode }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Session> {
        self.data.read().expect("not poisoned")
    }
}

impl Session {
    /// The degrees listed for tuples up to length `l`: one more than the degrees shown.
    fn k_top(&self, l: usize) -> usize {
        self.k_max.map_or(l, |k| k + 1)
    }

    /// The degrees shown up to length `l`.
    fn k_cap(&self, l: usize) -> usize {
        self.k_max.unwrap_or(l).min(l)
    }

    /// Every tuple up to length `l_max` and degree `k_top`, by source.
    fn enumerate(&self, l_max: usize, k_top: usize) -> Vec<Buckets> {
        let n = self.graph.n_vertices() as u32;
        let reach = vec![0u32; n as usize];
        (0..n)
            .into_par_iter()
            .map(|s| {
                let mut buckets = Buckets::new();
                buckets.entry((s, 0, 0)).or_default().push(s);
                if k_top > 0 {
                    enumerate_from(&self.graph, &[s], 0, l_max, k_top, &reach, &mut buckets);
                }
                buckets
            })
            .collect()
    }

    /// List the tuples longer than those listed, up to `l_max`, as new cells after the others (faces first: by degree,
    /// then source, target, length and lexicographically), and recompute the barcode over a field.
    fn list(&mut self, l_max: usize) {
        let k_top = self.k_top(l_max);
        let by_source = self.enumerate(l_max, k_top);
        let longer = |l: usize| self.listed.is_none_or(|listed| l > listed);
        let mut keys: Vec<(usize, u32, u32, usize)> = by_source
            .iter()
            .enumerate()
            .flat_map(|(s, buckets)| buckets.keys().map(move |&(t, l, k)| (k, s as u32, t, l)))
            .filter(|&(_, _, _, l)| longer(l))
            .collect();
        keys.sort_unstable();
        let first_new = self.tuples.len();
        for &(k, s, t, l) in &keys {
            for tuple in by_source[s as usize][&(t, l, k)].chunks_exact(k + 1) {
                self.index.insert(tuple.to_vec(), self.tuples.len());
                self.tuples.push(tuple.to_vec());
            }
        }
        let graph = &self.graph;
        let length = |tuple: &[u32]| tuple.windows(2).map(|w| graph.distance(w[0], w[1]) as usize).sum::<usize>();
        // Grow the complex (taken out of its spectral sequence and put back)
        let ring = self.modulus.map_or(Ring::Integers, Ring::Mod);
        let mut complex = std::mem::replace(&mut self.local, LocalSpectral::new(IntegralFiltered::default(), 1, None)).into_complex();
        let mut face: Vec<u32> = Vec::with_capacity(k_top + 1);
        for tuple in &self.tuples[first_new..] {
            let k = tuple.len() - 1;
            complex.degree.push(k);
            complex.step.push(length(tuple));
            let mut boundary = Vec::with_capacity(k + 1);
            if k > 0 {
                for i in 0..=k {
                    // Omitted if the neighbours of x_i are equal
                    if i > 0 && i < k && tuple[i - 1] == tuple[i + 1] {
                        continue;
                    }
                    face.clear();
                    face.extend_from_slice(&tuple[..i]);
                    face.extend_from_slice(&tuple[i + 1..]);
                    let f = self.index[&face];
                    boundary.push((f, if i % 2 == 0 { 1 } else { -1 }));
                }
            }
            complex.boundary.push(boundary);
        }
        self.listed = Some(l_max);
        let k_cap = self.k_cap(l_max);
        if let Some(modulus) = self.modulus {
            let (raw, values) = to_raw(&complex);
            self.bars = field_bars(raw, values, k_cap + 1, modulus)
                .into_iter()
                .map(|(degree, birth, death)| StepBar { degree, birth, death })
                .collect();
        }
        self.local = LocalSpectral::new(complex, k_cap + 1, Some(l_max)).over(ring);
    }
}

/// The barcode of `raw` (with `values`) over `Z/modulus`, up to degree `k_top`.
fn field_bars(raw: RawChain, values: Vec<f64>, k_top: usize, modulus: u64) -> Vec<(usize, usize, Option<usize>)> {
    use phlite::fields::{Z2, ZP};
    match modulus {
        2 => bars_of::<Z2>(raw, values, k_top),
        3 => bars_of::<ZP<3>>(raw, values, k_top),
        5 => bars_of::<ZP<5>>(raw, values, k_top),
        7 => bars_of::<ZP<7>>(raw, values, k_top),
        11 => bars_of::<ZP<11>>(raw, values, k_top),
        13 => bars_of::<ZP<13>>(raw, values, k_top),
        251 => bars_of::<ZP<251>>(raw, values, k_top),
        other => panic!("unsupported modulus {other}, expected one of {MODULI:?}"),
    }
}

/// An explicit complex over Z as a [`RawChain`] with its values (the steps).
fn to_raw(complex: &IntegralFiltered) -> (RawChain, Vec<f64>) {
    let mut raw = RawChain {
        dimensions: complex.degree.iter().map(|&d| d as i64).collect(),
        indptr: Vec::with_capacity(complex.degree.len() + 1),
        indices: vec![],
        coefficients: Some(vec![]),
    };
    raw.indptr.push(0);
    for row in &complex.boundary {
        for &(f, x) in row {
            raw.indices.push(f as i64);
            raw.coefficients.as_mut().expect("set").push(x);
        }
        raw.indptr.push(raw.indices.len() as i64);
    }
    (raw, complex.step.iter().map(|&s| s as f64).collect())
}

/// The MPSS of an [`Mpss`] session up to a length: a [`SpectralBackend`] (cells numbered as the session's tuples).
pub struct MpssView {
    data: Arc<RwLock<Session>>,
    l_max: usize,
    k_cap: usize,
    /// Over a field, the entries (from the barcode up to `l_max`)
    barcode: Option<BarcodeSpectral>,
}

impl MpssView {
    /// The length the view goes up to.
    pub fn l_max(&self) -> usize {
        self.l_max
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Session> {
        self.data.read().expect("not poisoned")
    }

    /// Whether `E^r_l` is determined by the tuples up to the view's length.
    fn known(&self, r: usize, l: usize) -> bool {
        l + r <= self.l_max + 1
    }
}

impl SpectralBackend for MpssView {
    fn n_steps(&self) -> usize {
        self.l_max + 1
    }

    fn n_degrees(&self) -> usize {
        self.k_cap + 1
    }

    fn entry(&self, r: usize, l: usize, k: usize) -> Result<Option<Group>, Overflow> {
        if let Some(barcode) = &self.barcode {
            return barcode.entry(r, l, k);
        }
        if r >= 1 && !self.known(r, l) {
            return Ok(None);
        }
        let session = self.read();
        if l >= session.local.n_steps() {
            return Ok(Some(Group::default()));
        }
        if let Some(group) = session.entries.lock().expect("not poisoned").get(&(r, l, k)) {
            return Ok(Some(group.clone()));
        }
        let group = session.local.entry(r, l, k)?;
        if let Some(group) = &group {
            session.entries.lock().expect("not poisoned").insert((r, l, k), group.clone());
        }
        Ok(group)
    }

    fn differential(&self, r: usize, l: usize, k: usize) -> Result<Option<Group>, Overflow> {
        if let Some(barcode) = &self.barcode {
            return barcode.differential(r, l, k);
        }
        if !self.known(r, l) {
            return Ok(None);
        }
        if k == 0 || l < r {
            return Ok(Some(Group::default()));
        }
        // Zero unless both ends are non-zero (as LocalSpectral checks, but through the cache)
        let is_zero = |e: Option<Group>| e.is_some_and(|g| g.is_zero());
        if is_zero(self.entry(r, l, k)?) || is_zero(self.entry(r, l - r, k - 1)?) {
            return Ok(Some(Group::default()));
        }
        let session = self.read();
        if let Some(group) = session.differentials.lock().expect("not poisoned").get(&(r, l, k)) {
            return Ok(Some(group.clone()));
        }
        let group = session.local.differential(r, l, k)?;
        if let Some(group) = &group {
            session.differentials.lock().expect("not poisoned").insert((r, l, k), group.clone());
        }
        Ok(group)
    }

    fn degenerates_at(&self) -> Option<usize> {
        match &self.barcode {
            Some(barcode) => barcode.degenerates_at(),
            // d^r goes down r lengths, so from r = l_max + 1 it has nowhere to go
            None => Some(self.l_max + 1),
        }
    }

    fn generators(&self, r: usize, l: usize, k: usize) -> Result<Option<(Group, Vec<ChainGenerator>)>, Overflow> {
        if r >= 1 && !self.known(r, l) {
            return Ok(None);
        }
        let session = self.read();
        if l >= session.local.n_steps() {
            return Ok(Some((Group::default(), vec![])));
        }
        session.local.generators(r, l, k)
    }

    fn classify(&self, r: usize, l: usize, k: usize, chain: &[(usize, i64)]) -> Result<Option<Vec<i128>>, Overflow> {
        if r >= 1 && !self.known(r, l) {
            return Ok(None);
        }
        let session = self.read();
        if l >= session.local.n_steps() {
            return Ok(chain.is_empty().then(Vec::new));
        }
        session.local.classify(r, l, k, chain)
    }

    fn has_generators(&self) -> bool {
        true
    }

    fn boundary(&self, chain: &[(usize, i64)]) -> Option<Vec<(usize, i64)>> {
        self.read().local.boundary(chain)
    }
}

/// The largest finite distance between two vertices of `graph` (0 if none).
pub fn largest_finite_distance(graph: &MagnitudeGraph) -> usize {
    let n = graph.n_vertices() as u32;
    (0..n)
        .flat_map(|a| (0..n).map(move |b| (a, b)))
        .map(|(a, b)| graph.distance(a, b))
        .filter(|&d| d != UNREACHABLE)
        .max()
        .unwrap_or(0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A session raised and lowered gives, at each length, what the one-shot functions compute from scratch: every
    /// entry and differential, over fields and the integers, with unit and weighted lengths; cells keep their numbers.
    #[test]
    fn sessions_match_computing_from_scratch() {
        let cycle = |n: u32| (0..n).map(|i| (i, (i + 1) % n, 1)).collect::<Vec<_>>();
        let mut sphere = cycle(4);
        sphere.extend((0..4).flat_map(|i| [(4, i, 1), (5, i, 1)]));
        let graphs: Vec<(usize, Vec<(u32, u32, u32)>)> = vec![
            (6, sphere),
            (4, cycle(4)),
            (4, vec![(0, 1, 2), (1, 2, 1), (2, 3, 3), (3, 0, 1), (0, 2, 2), (2, 0, 1)]),
        ];
        for (n, edges) in graphs {
            let graph = MagnitudeGraph::weighted(n, &edges);
            for modulus in [None, Some(2), Some(3)] {
                let session = Mpss::new(graph.clone(), None, modulus);
                let mut tuples: Vec<Vec<u32>> = vec![];
                for l_max in [2, 5, 3, 7, 6] {
                    let view = session.view(l_max);
                    assert_eq!(view.n_steps(), l_max + 1);
                    // Cells keep their numbers as the session grows
                    let now = session.tuples_from(0);
                    assert_eq!(now[..tuples.len()], tuples[..]);
                    tuples = now;
                    let r_max = l_max + 1;
                    match modulus {
                        Some(p) => {
                            let pages = mpss_pages(&graph, l_max, None, r_max, p);
                            for r in 1..=r_max {
                                for l in 0..=l_max {
                                    for k in 0..=l {
                                        let got = view.entry(r, l, k).unwrap().map(|g| g.rank);
                                        assert_eq!(got, pages[r - 1][l][k], "{edges:?} mod {p}, l_max {l_max}: E^{r} ({k}, {l})");
                                    }
                                }
                            }
                        }
                        None => {
                            let pages = mpss_integral(&graph, l_max, None, r_max).unwrap();
                            let scratch = LocalSpectral::new(integral_complex(&graph, l_max, l_max), l_max + 1, Some(l_max));
                            for r in 1..=r_max {
                                for l in 0..=l_max {
                                    for k in 0..=l {
                                        let at = format!("{edges:?} over Z, l_max {l_max}: E^{r} ({k}, {l})");
                                        assert_eq!(view.entry(r, l, k).unwrap(), pages[r - 1][l][k], "{at}");
                                        if l < scratch.n_steps() {
                                            assert_eq!(view.differential(r, l, k).unwrap(), scratch.differential(r, l, k).unwrap(), "d of {at}");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Counting without listing: what is listed up to 7, and more for 9 than for 7
                let counts = session.tuple_counts(7);
                assert_eq!(counts.iter().sum::<usize>(), session.n_tuples());
                assert_eq!(session.tuple_counts(9)[..=7], counts[..]);
                assert_eq!(session.listed(), Some(7));
                // Raising again reuses the integral entries computed (the cache only grows)
                if modulus.is_none() {
                    let cached = session.read().entries.lock().unwrap().len();
                    let _ = session.view(7).entry(1, 3, 2);
                    assert_eq!(session.read().entries.lock().unwrap().len(), cached);
                }
            }
        }
    }

    /// Eliminating unit pairs in each window (the default) gives the same entries and differentials as the whole
    /// windows, over Z and Z/p, with unit and weighted lengths.
    #[test]
    fn elimination_keeps_every_page() {
        let cycle = |n: u32| (0..n).map(|i| (i, (i + 1) % n, 1)).collect::<Vec<_>>();
        let mut sphere = cycle(4);
        sphere.extend((0..4).flat_map(|i| [(4, i, 1), (5, i, 1)]));
        let graphs: Vec<(usize, Vec<(u32, u32, u32)>, usize)> = vec![
            (6, sphere, 6),
            (4, cycle(4), 8),
            (5, vec![(0, 1, 1), (1, 0, 1), (1, 2, 1), (2, 3, 1), (3, 1, 1), (2, 4, 1), (4, 0, 1), (0, 2, 1)], 5),
            (4, vec![(0, 1, 2), (1, 2, 1), (2, 3, 3), (3, 0, 1), (0, 2, 2), (2, 0, 1)], 7),
        ];
        for (n, edges, l_max) in graphs {
            let graph = MagnitudeGraph::weighted(n, &edges);
            for ring in [Ring::Integers, Ring::Mod(2)] {
                let fast = LocalSpectral::new(integral_complex(&graph, l_max, l_max), l_max + 1, Some(l_max)).over(ring);
                let whole = fast.clone().without_elimination();
                for r in 1..=l_max + 1 {
                    for l in 0..=l_max {
                        for k in 0..=l.min(l_max) {
                            assert_eq!(fast.entry(r, l, k), whole.entry(r, l, k), "{edges:?} E^{r} ({k}, {l})");
                            assert_eq!(fast.differential(r, l, k), whole.differential(r, l, k), "{edges:?} d^{r} ({k}, {l})");
                        }
                    }
                }
            }
        }
    }
    use crate::magnitude::{magnitude_ranks, total_ranks, MagnitudeQuery};

    fn graphs() -> Vec<(usize, Vec<(u32, u32)>)> {
        let cycle = |n: u32| (0..n).map(|i| (i, (i + 1) % n)).collect::<Vec<_>>();
        let undirected = |e: Vec<(u32, u32)>| e.iter().flat_map(|&(a, b)| [(a, b), (b, a)]).collect::<Vec<_>>();
        vec![
            (4, cycle(4)),
            (5, cycle(5)),
            (5, undirected(cycle(5))),
            (4, vec![(0, 1), (1, 3), (0, 2), (2, 3)]),
            (5, vec![(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2), (1, 4)]),
        ]
    }

    /// E^1 is magnitude homology.
    #[test]
    fn first_page_is_magnitude_homology() {
        for (n, edges) in graphs() {
            let graph = MagnitudeGraph::new(n, &edges);
            let l_max = 4;
            let pages = mpss_pages(&graph, l_max, None, 1, 3);
            let mh = total_ranks(&magnitude_ranks(&graph, &MagnitudeQuery { l_max, ..Default::default() }, &[3], false), 0, l_max, None);
            for l in 0..=l_max {
                for k in 0..=l {
                    assert_eq!(pages[0][l][k], Some(mh[l][k]), "{edges:?} ({k}, {l})");
                }
            }
        }
    }

    /// Each page is a subquotient of the one before, so no rank grows.
    #[test]
    fn pages_shrink() {
        for (n, edges) in graphs() {
            let graph = MagnitudeGraph::new(n, &edges);
            let pages = mpss_pages(&graph, 5, None, 4, 2);
            for r in 1..pages.len() {
                for (l, row) in pages[r].iter().enumerate() {
                    for (k, &e) in row.iter().enumerate() {
                        if let (Some(e), Some(before)) = (e, pages[r - 1][l][k]) {
                            assert!(e <= before);
                        }
                    }
                }
            }
        }
    }

    /// Directed cycles: path homology of the directed m-cycle (m >= 3) is that of a circle (Grigor'yan, Lin, Muranov
    /// and Yau), so the E^2 diagonal has rank 1 in degrees 0 and 1 and 0 above.
    #[test]
    fn directed_cycle_path_homology() {
        for m in 3..7u32 {
            let edges: Vec<(u32, u32)> = (0..m).map(|i| (i, (i + 1) % m)).collect();
            let graph = MagnitudeGraph::new(m as usize, &edges);
            let pages = mpss_pages(&graph, 4, None, 2, 2);
            let e2 = &pages[1];
            // E^2_{0,0} = PH_0 = Z (connected), E^2_{1,1} = PH_1 = Z, E^2_{2,2} = PH_2 = 0
            assert_eq!(e2[0][0], Some(1), "m={m}");
            assert_eq!(e2[1][1], Some(1), "m={m}");
            assert_eq!(e2[2][2], Some(0), "m={m}");
        }
    }

    /// Hepworth and Roff, Theorem 8.2: for the directed m-cycle (m >= 3), magnitude homology and bigraded path
    /// homology live in bidegrees (k, l) = (2i, mi) and (2i + 1, mi + 1), of rank m and 1; E^2 = ... = E^{m-1}, and
    /// E^m is a single generator at (0, 0).
    #[test]
    fn directed_cycles_hepworth_roff() {
        for m in 3..6usize {
            let edges: Vec<(u32, u32)> = (0..m as u32).map(|i| (i, (i + 1) % m as u32)).collect();
            let graph = MagnitudeGraph::new(m, &edges);
            let l_max = 2 * m + 1;
            let pages = mpss_pages(&graph, l_max, Some(5), m, 2);
            let special = |k: usize, l: usize| (0..=2).any(|i| (k, l) == (2 * i, m * i) || (k, l) == (2 * i + 1, m * i + 1));
            for (l, row) in pages[0].iter().enumerate() {
                for (k, &e) in row.iter().enumerate() {
                    let want = if special(k, l) { m } else { 0 };
                    assert_eq!(e, Some(want), "E1 m={m} ({k}, {l})");
                }
            }
            for r in 2..m {
                for (l, row) in pages[r - 1].iter().enumerate() {
                    for (k, &e) in row.iter().enumerate() {
                        if let Some(e) = e {
                            assert_eq!(e, usize::from(special(k, l)), "E{r} m={m} ({k}, {l})");
                        }
                    }
                }
            }
            for (l, row) in pages[m - 1].iter().enumerate() {
                for (k, &e) in row.iter().enumerate() {
                    if let Some(e) = e {
                        assert_eq!(e, usize::from((k, l) == (0, 0)), "E{m} m={m} ({k}, {l})");
                    }
                }
            }
        }
    }

    /// Hepworth and Roff, Theorem 9.3: for the bi-directed cycle C_{m,n} (directed paths of lengths m and n from one
    /// vertex to another), with M = max(m, n) >= 3, bigraded path homology is a single generator in each of the
    /// bidegrees (k, l) = (0, 0), (1, 1) and (2, M); E^2 = ... = E^{M-1}, and E^M is a single generator at (0, 0).
    #[test]
    fn bidirected_cycles_hepworth_roff() {
        for (m, n) in [(3, 1), (3, 2), (3, 3), (4, 1), (4, 3), (5, 2)] {
            // 0 is the source, 1 the sink; then the inner vertices of the top path, then those of the bottom one
            let path = |len: usize, first: u32| -> Vec<(u32, u32)> {
                let mut vertices = vec![0];
                vertices.extend(first..first + len as u32 - 1);
                vertices.push(1);
                vertices.windows(2).map(|w| (w[0], w[1])).collect()
            };
            let mut edges = path(m, 2);
            edges.extend(path(n, 2 + m as u32 - 1));
            let n_vertices = 2 + (m - 1) + (n - 1);
            let graph = MagnitudeGraph::new(n_vertices, &edges);
            let big = m.max(n);
            let l_max = 2 * big + 1;
            let pages = mpss_pages(&graph, l_max, Some(4), big, 2);
            let special = |k: usize, l: usize| [(0, 0), (1, 1), (2, big)].contains(&(k, l));
            for r in 2..big {
                for (l, row) in pages[r - 1].iter().enumerate() {
                    for (k, &e) in row.iter().enumerate() {
                        if let Some(e) = e {
                            assert_eq!(e, usize::from(special(k, l)), "C_({m},{n}) E{r} ({k}, {l})");
                        }
                    }
                }
            }
            for (l, row) in pages[big - 1].iter().enumerate() {
                for (k, &e) in row.iter().enumerate() {
                    if let Some(e) = e {
                        assert_eq!(e, usize::from((k, l) == (0, 0)), "C_({m},{n}) E{big} ({k}, {l})");
                    }
                }
            }
        }
    }

    /// The prime-power (elementary) divisors of a torsion part, sorted.
    fn elementary(torsion: &[u128]) -> Vec<u128> {
        let mut out = vec![];
        for &t in torsion {
            let (mut t, mut p) = (t, 2u128);
            while t > 1 {
                let mut q = 1;
                while t % p == 0 {
                    t /= p;
                    q *= p;
                }
                if q > 1 {
                    out.push(q);
                }
                p += 1;
            }
        }
        out.sort_unstable();
        out
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn integral_pages_match_fields_and_magnitude_homology() {
        use crate::magnitude::magnitude_integral;
        for (n, edges) in graphs() {
            let graph = MagnitudeGraph::new(n, &edges);
            let l_max = 4;
            let r_max = 3;
            let integral = mpss_integral(&graph, l_max, None, r_max).unwrap();
            // Free ranks are the dimensions over Z/251
            let field = mpss_pages(&graph, l_max, None, r_max, 251);
            for r in 0..r_max {
                for l in 0..=l_max {
                    for k in 0..=l {
                        assert_eq!(
                            integral[r][l][k].as_ref().map(|g| g.rank),
                            field[r][l][k],
                            "{edges:?}: E^{} ({k}, {l})",
                            r + 1
                        );
                    }
                }
            }
            // E^1 is integral magnitude homology, the sum over pairs
            let pairs = magnitude_integral(&graph, &MagnitudeQuery { l_max, ..Default::default() }, false);
            for l in 0..=l_max {
                for k in 0..=l {
                    let (mut rank, mut torsion) = (0, vec![]);
                    for pair in &pairs {
                        if let Some(Some((r, t))) = pair.groups.get(l).and_then(|row| row.get(k)) {
                            rank += r;
                            torsion.extend(t.iter().copied());
                        }
                    }
                    let e1 = integral[0][l][k].clone().unwrap();
                    assert_eq!((e1.rank, elementary(&e1.torsion)), (rank, elementary(&torsion)), "{edges:?} ({k}, {l})");
                }
            }
        }
    }

}
