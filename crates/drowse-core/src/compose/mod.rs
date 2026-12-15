//! Composition: resolved steering terms to one [`Program`].
//!
//! A host resolves a steering stack head (loading profiles, manifolds and
//! unit statistics) and feeds each term to a [`Composer`]; [`Composer::finish`]
//! synthesizes each trigger group's affine terms into one frame per layer,
//! lowers the curved terms, orthogonalizes the affine frames against the
//! curved ones, lowers the unit ablations, and returns the program. Nothing
//! here touches a model: the host keeps scopes, the stack, caching and
//! loading.
//!
//! Also here, for the host's term editor and scope policy:
//! [`select_term_layers`] (a term's `{…}` clause), [`affine_manifold_push`],
//! [`resolve_scope_role`] and [`term_layers`].

pub mod lower;
pub mod synth;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::error::{CoreError, ErrorKind, Result};
use crate::fit::domain::Domain;
use crate::fit::fold::fold_directions_to_subspace;
use crate::fit::manifold::Manifold;
use crate::fit::subspace::{Matrix, dot, lift, rbf_cardinal_weights};
use crate::fit::whitener::Whitener;
use crate::ir::{Control, LayerScope, Position, split_layer_clause};
use crate::layers::{format_layer_indices, workspace_layer_indices};
use crate::program::{
    ALWAYS, Ablate, Affine, ControlId, Curved, DenseUnits, Frame, LayerOps, ModelShape,
    PROGRAM_FORMAT, Program, ReadRows, ResidualWrite, Rows, SitePoint, SparseExpert, SparseNeuron,
    SparseUnits, StateDecl, Surface, UnitWrite, WriteRows, to_f32,
};
use crate::pyfmt::{float_repr, fmt_g, str_repr};
use lower::{
    COLD_GN_STEPS, CURVED_ORTHO_TOL, DAMPING, MANIFOLD_ALONG_GAIN, MANIFOLD_ONTO_GAIN, NORM_CAP,
    WARM_GN_STEPS, frame_overlap, lower_affine, manifold_layer_shares, stack_frames,
};
use synth::{AblateFragment, PushFragment, SYNTH_EPS, list, synthesize_subspace};

/// Where a unit ablation applies: a dense site's input, or a sparse layer's
/// experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum UnitPoint {
    Dense(SitePoint),
    Experts,
}

/// One unit mean-ablation as the host resolved it: coordinates
/// `[start, stop)` of a `width`-wide site at `layer` become
/// `(1 − coeff)·x + coeff·mean`. On a sparse layer `start` is a neuron, or
/// (`expert`) an expert whose mean is its mean output (`[D]`).
#[derive(Clone, Debug)]
pub struct UnitSpec {
    pub layer: usize,
    pub point: UnitPoint,
    pub expert: bool,
    pub start: usize,
    pub stop: usize,
    pub width: usize,
    pub mean: Vec<f64>,
}

#[derive(Clone, Debug)]
struct Group {
    control: ControlId,
    push: Vec<PushFragment>,
    ablate: Vec<AblateFragment>,
}

#[derive(Clone, Debug)]
struct CurvedTerm {
    name: String,
    manifold: Arc<Manifold>,
    position: Vec<f64>,
    along: f64,
    onto: f64,
    control: ControlId,
    shares: BTreeMap<usize, f64>,
}

#[derive(Clone, Debug)]
struct UnitTerm {
    spec: UnitSpec,
    coeff: f64,
    control: ControlId,
}

/// Builds one [`Program`] from resolved terms, in the stack head's order.
///
/// Affine terms (vectors, projections, affine `%`, `!`) group by control in
/// first-use order; each group becomes one merged frame per layer. Curved
/// `%` terms and unit ablations register one by one. Every `add_*` checks
/// its term as it registers; synthesis and lowering errors raise from
/// [`Composer::finish`].
#[derive(Clone, Debug)]
pub struct Composer {
    n_layers: usize,
    means: BTreeMap<usize, Vec<f64>>,
    whitener: Option<Arc<Whitener>>,
    controls: Vec<Control>,
    groups: Vec<Group>,
    curved: Vec<CurvedTerm>,
    units: Vec<UnitTerm>,
}

impl Composer {
    /// A composer for an `n_layers` model against the neutral `means`
    /// (`{layer: [D]}`) and the neutral whitener.
    pub fn new(
        n_layers: usize,
        means: BTreeMap<usize, Vec<f64>>,
        whitener: Option<Arc<Whitener>>,
    ) -> Self {
        Self {
            n_layers,
            means,
            whitener,
            controls: vec![Control::BOTH],
            groups: Vec::new(),
            curved: Vec::new(),
            units: Vec::new(),
        }
    }

    fn control_id(&mut self, control: &Control) -> ControlId {
        match self.controls.iter().position(|c| c == control) {
            Some(i) => i as ControlId,
            None => {
                self.controls.push(control.clone());
                (self.controls.len() - 1) as ControlId
            }
        }
    }

    fn group(&mut self, control: &Control) -> &mut Group {
        let id = self.control_id(control);
        let index = match self.groups.iter().position(|g| g.control == id) {
            Some(i) => i,
            None => {
                self.groups.push(Group {
                    control: id,
                    push: Vec::new(),
                    ablate: Vec::new(),
                });
                self.groups.len() - 1
            }
        };
        &mut self.groups[index]
    }

    /// A raw push fragment (per layer write rows, target coordinates in
    /// them, and a strength) into `control`'s group.
    pub fn add_push(&mut self, fragment: PushFragment, control: &Control) {
        self.group(control).push.push(fragment);
    }

    /// A raw ablation fragment into `control`'s group.
    pub fn add_ablate(&mut self, fragment: AblateFragment, control: &Control) {
        self.group(control).ablate.push(fragment);
    }

    /// A steering vector or a projected profile (`{layer: δ}`) pushed by
    /// `alpha`: restricted to its `{…}` clause, folded to a neutral-anchored
    /// one-node ray, and pushed label-form like an affine `%` term. `name`
    /// is the stack key (with its clause); the fold is named by the bare key.
    pub fn add_vector(
        &mut self,
        name: &str,
        directions: &BTreeMap<usize, Vec<f64>>,
        alpha: f64,
        control: &Control,
        scope: &LayerScope,
    ) -> Result<()> {
        let keep = select_term_layers(name, directions.keys().copied(), scope, self.n_layers)?;
        let directions = restrict(directions, keep.as_deref());
        if directions.is_empty() {
            return Ok(());
        }
        let (bare, _) = split_layer_clause(name)?;
        let folded = fold_directions_to_subspace(
            bare,
            &directions,
            &self.means,
            self.whitener.as_deref(),
            "+",
            "raw",
        )?;
        let (basis, coords) =
            affine_manifold_push(&folded, &Position::Label(folded.node_labels[0].clone()))?;
        self.add_push(
            PushFragment {
                basis,
                coords,
                coeff: alpha,
            },
            control,
        );
        Ok(())
    }

    /// A `!` ablation of a profile (`{layer: δ}`) by the signed fraction
    /// `coeff`, restricted to its `{…}` clause.
    pub fn add_ablation(
        &mut self,
        name: &str,
        directions: &BTreeMap<usize, Vec<f64>>,
        coeff: f64,
        control: &Control,
        scope: &LayerScope,
    ) -> Result<()> {
        let keep = select_term_layers(name, directions.keys().copied(), scope, self.n_layers)?;
        let directions = restrict(directions, keep.as_deref())
            .into_iter()
            .map(|(layer, d)| {
                let width = d.len();
                (
                    layer,
                    Matrix {
                        rows: 1,
                        cols: width,
                        data: d,
                    },
                )
            })
            .collect();
        self.add_ablate(AblateFragment { directions, coeff }, control);
        Ok(())
    }

    /// A `%` term. An affine fit joins its control's group as a rank-R push
    /// toward the position's per-layer coordinates, by `along`; a curved fit
    /// registers on its own, its `along`/`onto` fractions in `[0, 1]`.
    /// `term` is the stack key (named by a layer-clause error), `name` the
    /// manifold's registry key (named by the curved checks and overlap).
    #[allow(clippy::too_many_arguments)]
    pub fn add_manifold(
        &mut self,
        term: &str,
        name: &str,
        manifold: Arc<Manifold>,
        position: &Position,
        along: f64,
        onto: f64,
        control: &Control,
        scope: &LayerScope,
    ) -> Result<()> {
        let keep = select_term_layers(term, manifold.layers.keys().copied(), scope, self.n_layers)?;
        let Some(first) = manifold.layers.values().next() else {
            return Err(CoreError::new(
                ErrorKind::Value,
                format!("manifold {} has no fitted layers", str_repr(&manifold.name)),
            ));
        };
        if first.is_affine() {
            let (basis, coords) = affine_manifold_push(&manifold, position)?;
            self.add_push(
                PushFragment {
                    basis: restrict(&basis, keep.as_deref()),
                    coords: restrict(&coords, keep.as_deref()),
                    coeff: along,
                },
                control,
            );
            return Ok(());
        }
        if along < 0.0 || onto < 0.0 {
            return Err(CoreError::new(
                ErrorKind::SteeringComposition,
                format!(
                    "manifold {} is curved, so its along/onto coefficients are fractions in \
                     [0, 1]; got along={}, onto={}. A curved position has no opposite, so the \
                     term cannot be negated or inverted; steer toward a different position.",
                    str_repr(name),
                    fmt_g(along),
                    fmt_g(onto)
                ),
            ));
        }
        if let Some(layers) = &keep
            && (layers.is_empty() || layers.iter().any(|l| !manifold.layers.contains_key(l)))
        {
            let mut sorted = layers.clone();
            sorted.sort_unstable();
            let fitted: Vec<usize> = manifold.layers.keys().copied().collect();
            return Err(CoreError::new(
                ErrorKind::SteeringComposition,
                format!(
                    "manifold {} cannot act on layers {}; it is fitted at {}",
                    str_repr(name),
                    list(&sorted),
                    list(&fitted)
                ),
            ));
        }
        if manifold.layers.values().any(|s| s.is_affine()) {
            return Err(CoreError::new(
                ErrorKind::Value,
                format!(
                    "manifold {} cannot mix affine and curved layers",
                    str_repr(&manifold.name)
                ),
            ));
        }
        let resolved = resolve_position(&manifold, position)?;
        let n = manifold.domain.intrinsic_dim();
        if resolved.len() != n {
            return Err(CoreError::new(
                ErrorKind::ManifoldArity,
                format!(
                    "manifold {} has a {n}-dimensional domain but the steering position has {} \
                     coordinate(s)",
                    str_repr(name),
                    resolved.len()
                ),
            ));
        }
        let shares = manifold_layer_shares(&manifold, keep.as_deref())?;
        let control = self.control_id(control);
        self.curved.push(CurvedTerm {
            name: name.to_owned(),
            manifold,
            position: resolved,
            along,
            onto,
            control,
            shares,
        });
        Ok(())
    }

    /// A unit mean-ablation blended by `coeff`.
    pub fn add_unit(
        &mut self,
        name: &str,
        spec: UnitSpec,
        coeff: f64,
        control: &Control,
    ) -> Result<()> {
        if !(spec.start < spec.stop && spec.stop <= spec.width) {
            return Err(CoreError::new(
                ErrorKind::Value,
                format!(
                    "unit span [{}, {}) is outside width {}",
                    spec.start, spec.stop, spec.width
                ),
            ));
        }
        if !spec.expert && spec.mean.len() != spec.stop - spec.start {
            return Err(CoreError::new(
                ErrorKind::Value,
                "unit mean does not cover its span",
            ));
        }
        if !coeff.is_finite() {
            return Err(CoreError::new(
                ErrorKind::SteeringComposition,
                format!(
                    "unit ablation {} needs a finite coefficient, got {}",
                    str_repr(name),
                    float_repr(coeff)
                ),
            ));
        }
        let control = self.control_id(control);
        self.units.push(UnitTerm {
            spec,
            coeff,
            control,
        });
        Ok(())
    }

    /// Synthesize, lower and assemble the program.
    pub fn finish(self) -> Result<Program> {
        let whitener = self.whitener.as_deref();
        let mut synthesized = Vec::new();
        for group in &self.groups {
            let synth =
                synthesize_subspace(&group.push, &group.ablate, &self.means, whitener, SYNTH_EPS)?;
            if !synth.is_empty() {
                synthesized.push((group.control, synth));
            }
        }

        let mut layers: BTreeMap<u32, LayerOps> = BTreeMap::new();
        let mut state = Vec::new();
        let curved_frames = self.lower_curved(&mut layers, &mut state)?;

        for (control, synth) in &synthesized {
            for (layer, low) in lower_affine(synth, &curved_frames)? {
                let offset = low.offset();
                let push = offset.iter().any(|v| *v != 0.0).then(|| to_f32(&offset));
                let active: Vec<usize> = (0..low.kappa.len())
                    .filter(|i| low.kappa[*i] != 0.0)
                    .collect();
                let ablate = (!active.is_empty()).then(|| {
                    let write = low.basis.select_rows(&active);
                    let read = low.read.select_rows(&active);
                    let mean_proj: Vec<f64> = (0..read.rows)
                        .map(|r| dot(&low.mean, read.row(r)))
                        .collect();
                    let scale: Vec<f64> = active
                        .iter()
                        .map(|i| low.eff_along * low.kappa[*i])
                        .collect();
                    Ablate {
                        read: ReadRows(Rows::from_f64(read.rows, read.cols, &read.data)),
                        write: WriteRows(Rows::from_f64(write.rows, write.cols, &write.data)),
                        scale: to_f32(&scale),
                        mean_proj: to_f32(&mean_proj),
                    }
                });
                layers
                    .entry(layer as u32)
                    .or_default()
                    .residual
                    .push(ResidualWrite::Affine(Affine {
                        control: *control,
                        eff_along: low.eff_along as f32,
                        push,
                        ablate,
                    }));
            }
        }

        self.lower_units(&mut layers)?;

        let d_model = match self.means.values().next() {
            Some(mean) => mean.len(),
            None => self
                .curved
                .first()
                .and_then(|t| t.manifold.layers.values().next())
                .map_or(0, |s| s.basis.cols),
        } as u32;
        Ok(compact(Program {
            format: PROGRAM_FORMAT,
            shape: ModelShape {
                n_layers: self.n_layers as u32,
                d_model,
            },
            controls: self.controls,
            gate_keys: Vec::new(),
            layers,
            state,
            reads: Vec::new(),
            gate_sources: Vec::new(),
        }))
    }

    /// Curved writes (before every affine write at their layer) and the
    /// stacked curved frame per layer the affine frames orthogonalize
    /// against. Two curved frames sharing a layer must be near-orthogonal.
    fn lower_curved(
        &self,
        layers: &mut BTreeMap<u32, LayerOps>,
        state: &mut Vec<StateDecl>,
    ) -> Result<BTreeMap<usize, (Matrix, Matrix)>> {
        let mut frames: BTreeMap<usize, (Matrix, Matrix)> = BTreeMap::new();
        let mut owner: BTreeMap<usize, &str> = BTreeMap::new();
        for term in &self.curved {
            let manifold = &term.manifold;
            let domain = &manifold.domain;
            let along = term.along.min(1.0);
            let onto = term.onto.min(1.0);
            let periodic = matches!(domain, Domain::Box(axes) if axes.iter().any(|a| a.periodic));
            let target = domain.clamp(&term.position);
            for (layer, share) in &term.shares {
                let sub = &manifold.layers[layer];
                match frames.get(layer) {
                    Some(prev) => {
                        let cross = frame_overlap(&sub.basis, &prev.1);
                        if cross > CURVED_ORTHO_TOL {
                            return Err(CoreError::new(
                                ErrorKind::OverlappingManifold,
                                format!(
                                    "manifolds '{}' and '{}' both cover layer {layer} with \
                                     non-orthogonal subspaces (max |cosine| = {cross:.3} > {}); \
                                     curved manifolds sharing a layer must be orthogonal",
                                    owner[layer],
                                    term.name,
                                    float_repr(CURVED_ORTHO_TOL)
                                ),
                            ));
                        }
                        let stacked = stack_frames(prev, (&sub.basis, &sub.read));
                        frames.insert(*layer, stacked);
                    }
                    None => {
                        frames.insert(*layer, (sub.basis.clone(), sub.read.clone()));
                        owner.insert(*layer, &term.name);
                    }
                }
                let Some(origin) = manifold.origins.get(layer) else {
                    return Err(CoreError::new(
                        ErrorKind::Value,
                        format!(
                            "curved manifold {} has no neutral origin for layer {layer}",
                            str_repr(&manifold.name)
                        ),
                    ));
                };
                let eff_along = if periodic {
                    (along * MANIFOLD_ALONG_GAIN).min(1.0)
                } else {
                    along * share * MANIFOLD_ALONG_GAIN
                };
                let eff_onto = (onto * share * MANIFOLD_ONTO_GAIN).min(1.0);
                if eff_along == 0.0 && eff_onto == 0.0 {
                    continue;
                }
                let surface = sub.surface.as_ref().ok_or_else(|| {
                    CoreError::new(
                        ErrorKind::Value,
                        format!(
                            "manifold {} layer {layer} has no curved surface",
                            str_repr(&manifold.name)
                        ),
                    )
                })?;
                let rows = |m: &Matrix| Rows::from_f64(m.rows, m.cols, &m.data);
                let sigma = match (&surface.sigma_rbf_weights, &surface.sigma_poly_coeffs) {
                    (Some(w), Some(p)) => Some((rows(w), rows(p))),
                    _ => None,
                };
                let foot = state.len() as u32;
                state.push(StateDecl {
                    len: domain.intrinsic_dim() as u32,
                });
                layers
                    .entry(*layer as u32)
                    .or_default()
                    .residual
                    .push(ResidualWrite::Curved(Box::new(Curved {
                        control: term.control,
                        name: term.name.clone(),
                        frame: Frame {
                            mean: to_f32(&sub.mean),
                            basis: WriteRows(rows(&sub.basis)),
                            read: ReadRows(rows(&sub.read)),
                        },
                        surface: Surface {
                            node_params: rows(&surface.node_params),
                            rbf_weights: rows(&surface.rbf_weights),
                            poly_coeffs: rows(&surface.poly_coeffs),
                            coord_offset: to_f32(&sub.coord_offset),
                            coord_scale: to_f32(&sub.coord_scale),
                            sigma,
                        },
                        domain: domain.clone(),
                        target: to_f32(&target),
                        origin: to_f32(&domain.clamp(origin)),
                        along: eff_along as f32,
                        onto: eff_onto as f32,
                        norm_cap: NORM_CAP as f32,
                        damping: DAMPING as f32,
                        foot,
                        cold_steps: COLD_GN_STEPS,
                        warm_steps: WARM_GN_STEPS,
                    })));
            }
        }
        Ok(frames)
    }

    /// One write per site and control, in first-use order. Dense terms
    /// compose per coordinate in registration order (`keep ← keep·(1−c)`,
    /// `shift ← shift·(1−c) + c·mean`), which is applying each in turn; a
    /// sparse layer's terms compose the same way per neuron and expert.
    fn lower_units(&self, layers: &mut BTreeMap<u32, LayerOps>) -> Result<()> {
        type Site = (usize, UnitPoint);
        type Groups<'a> = Vec<(ControlId, Vec<&'a UnitTerm>)>;
        let mut sites: Vec<(Site, Groups<'_>)> = Vec::new();
        for term in &self.units {
            let site = (term.spec.layer, term.spec.point);
            let index = match sites.iter().position(|(s, _)| *s == site) {
                Some(i) => i,
                None => {
                    sites.push((site, Vec::new()));
                    sites.len() - 1
                }
            };
            let groups = &mut sites[index].1;
            match groups.iter_mut().find(|(c, _)| *c == term.control) {
                Some((_, members)) => members.push(term),
                None => groups.push((term.control, vec![term])),
            }
        }
        for ((layer, point), groups) in sites {
            for (control, members) in groups {
                let write = match point {
                    UnitPoint::Experts => UnitWrite::Sparse(lower_sparse(control, &members)),
                    UnitPoint::Dense(point) => {
                        UnitWrite::Dense(lower_dense(control, point, &members)?)
                    }
                };
                layers.entry(layer as u32).or_default().units.push(write);
            }
        }
        Ok(())
    }
}

fn lower_dense(control: ControlId, point: SitePoint, members: &[&UnitTerm]) -> Result<DenseUnits> {
    let width = members[0].spec.width;
    let mut keep = vec![1.0_f64; width];
    let mut shift = vec![0.0_f64; width];
    let mut touched = BTreeSet::new();
    for term in members {
        if term.spec.width != width {
            return Err(CoreError::new(
                ErrorKind::Value,
                "unit terms on one module disagree on its width",
            ));
        }
        let c = term.coeff;
        for (offset, coord) in (term.spec.start..term.spec.stop).enumerate() {
            keep[coord] *= 1.0 - c;
            shift[coord] = shift[coord] * (1.0 - c) + c * term.spec.mean[offset];
            touched.insert(coord);
        }
    }
    let coords: Vec<u32> = touched.iter().map(|c| *c as u32).collect();
    Ok(DenseUnits {
        control,
        point,
        width: width as u32,
        keep: touched.iter().map(|c| keep[*c] as f32).collect(),
        shift: touched.iter().map(|c| shift[*c] as f32).collect(),
        coords,
        from_position: 1,
    })
}

fn lower_sparse(control: ControlId, members: &[&UnitTerm]) -> SparseUnits {
    let mut neurons: Vec<(usize, f64, f64)> = Vec::new();
    let mut experts: Vec<(usize, f64, Vec<f64>)> = Vec::new();
    for term in members {
        let c = term.coeff;
        if term.spec.expert {
            let index = term.spec.start;
            let slot = match experts.iter().position(|e| e.0 == index) {
                Some(i) => i,
                None => {
                    experts.push((index, 1.0, vec![0.0; term.spec.mean.len()]));
                    experts.len() - 1
                }
            };
            let (_, keep, bias) = &mut experts[slot];
            *keep *= 1.0 - c;
            for (b, m) in bias.iter_mut().zip(&term.spec.mean) {
                *b = *b * (1.0 - c) + c * m;
            }
        } else {
            let index = term.spec.start;
            let slot = match neurons.iter().position(|n| n.0 == index) {
                Some(i) => i,
                None => {
                    neurons.push((index, 1.0, 0.0));
                    neurons.len() - 1
                }
            };
            let (_, keep, bias) = &mut neurons[slot];
            *keep *= 1.0 - c;
            *bias = *bias * (1.0 - c) + c * term.spec.mean[0];
        }
    }
    SparseUnits {
        control,
        neurons: neurons
            .into_iter()
            .map(|(index, keep, bias)| SparseNeuron {
                index: index as u32,
                keep: keep as f32,
                bias: bias as f32,
            })
            .collect(),
        experts: experts
            .into_iter()
            .map(|(index, keep, bias)| SparseExpert {
                index: index as u32,
                keep: keep as f32,
                bias: to_f32(&bias),
            })
            .collect(),
        from_position: 1,
    }
}

/// Keep only the controls the writes use (`ALWAYS` stays first), renumber
/// the writes, and list the gate keys in first-use order.
fn compact(mut program: Program) -> Program {
    let mut used = vec![false; program.controls.len()];
    used[ALWAYS as usize] = true;
    for ops in program.layers.values() {
        for write in &ops.residual {
            used[write.control() as usize] = true;
        }
        for write in &ops.units {
            used[write.control() as usize] = true;
        }
    }
    let mut remap = vec![0; program.controls.len()];
    let mut controls = Vec::new();
    for (old, control) in program.controls.iter().enumerate() {
        if used[old] {
            remap[old] = controls.len() as ControlId;
            controls.push(control.clone());
        }
    }
    for ops in program.layers.values_mut() {
        for write in &mut ops.residual {
            match write {
                ResidualWrite::Curved(c) => c.control = remap[c.control as usize],
                ResidualWrite::Affine(a) => a.control = remap[a.control as usize],
            }
        }
        for write in &mut ops.units {
            match write {
                UnitWrite::Dense(d) => d.control = remap[d.control as usize],
                UnitWrite::Sparse(s) => s.control = remap[s.control as usize],
            }
        }
    }
    let mut gate_keys: Vec<String> = Vec::new();
    for control in &controls {
        if let Some(gate) = &control.gate
            && !gate_keys.contains(&gate.probe)
        {
            gate_keys.push(gate.probe.clone());
        }
    }
    let (reads, gate_sources) = crate::reads::lower_reads(&gate_keys);
    program.controls = controls;
    program.gate_keys = gate_keys;
    program.reads = reads;
    program.gate_sources = gate_sources;
    program
}

fn restrict<T: Clone>(map: &BTreeMap<usize, T>, layers: Option<&[usize]>) -> BTreeMap<usize, T> {
    match layers {
        None => map.clone(),
        Some(layers) => layers
            .iter()
            .filter_map(|l| map.get(l).map(|v| (*l, v.clone())))
            .collect(),
    }
}

/// The layers a term acts on, or `None` for every layer it is fitted at.
///
/// An index scope must lie inside `fitted`; `workspace` resolves against
/// the model depth and intersects `fitted`. A layer outside the fit, or an
/// empty workspace intersection, is a `SteeringCompositionError` naming the
/// term and its fitted layers. Indices come back as given.
pub fn select_term_layers(
    term: &str,
    fitted: impl IntoIterator<Item = usize>,
    scope: &LayerScope,
    n_layers: usize,
) -> Result<Option<Vec<usize>>> {
    let have: BTreeSet<usize> = fitted.into_iter().collect();
    let have_text = if have.is_empty() {
        "none".to_owned()
    } else {
        format_layer_indices(have.iter().map(|l| *l as i64))
    };
    match scope {
        LayerScope::Fitted => Ok(None),
        LayerScope::Workspace => {
            let all: Vec<i64> = (0..n_layers as i64).collect();
            let band = workspace_layer_indices(&all, n_layers as i64);
            let chosen: Vec<usize> = band
                .iter()
                .map(|l| *l as usize)
                .filter(|l| have.contains(l))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            if chosen.is_empty() {
                let band_text = if band.is_empty() {
                    "none".to_owned()
                } else {
                    format_layer_indices(band)
                };
                return Err(CoreError::new(
                    ErrorKind::SteeringComposition,
                    format!(
                        "steering term {} selects the workspace band (layers {band_text}) but is \
                         fitted at layers {have_text}",
                        str_repr(term)
                    ),
                ));
            }
            Ok(Some(chosen))
        }
        LayerScope::Indices(indices) => {
            let missing: BTreeSet<i64> = indices
                .iter()
                .filter(|l| !have.contains(&(**l as usize)))
                .map(|l| *l as i64)
                .collect();
            if !missing.is_empty() {
                return Err(CoreError::new(
                    ErrorKind::SteeringComposition,
                    format!(
                        "steering term {} selects layer(s) {} it is not fitted at; fitted \
                         layers: {have_text}",
                        str_repr(term),
                        format_layer_indices(missing)
                    ),
                ));
            }
            Ok(Some(indices.iter().map(|l| *l as usize).collect()))
        }
    }
}

fn unknown_label(manifold: &Manifold, label: &str) -> CoreError {
    let mut known: Vec<&String> = manifold.node_labels.iter().collect();
    known.sort();
    CoreError::new(
        ErrorKind::UnknownManifoldLabel,
        format!(
            "manifold {} has no node labeled {}; known labels: [{}]",
            str_repr(&manifold.name),
            str_repr(label),
            known
                .iter()
                .map(|l| str_repr(l))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    )
}

/// A position's authoring coordinates: a label's node row, or the
/// coordinates as given.
pub fn resolve_position(manifold: &Manifold, position: &Position) -> Result<Vec<f64>> {
    match position {
        Position::Coords(coords) => Ok(coords.clone()),
        Position::Label(label) => {
            let index = manifold
                .node_labels
                .iter()
                .position(|l| l == label)
                .ok_or_else(|| unknown_label(manifold, label))?;
            Ok(manifold.node_coords.row(index).to_vec())
        }
    }
}

/// The node nearest a position: a label's own node, else the least
/// chordal distance between clamped embeddings (the first on ties). A
/// manifold with no nodes is a `ValueError`; so is a coordinate position of
/// the wrong arity.
pub fn nearest_node(manifold: &Manifold, position: &Position) -> Result<usize> {
    if manifold.node_coords.data.is_empty() || manifold.node_labels.is_empty() {
        return Err(CoreError::new(
            ErrorKind::Value,
            format!(
                "manifold {} carries no node coords — cannot resolve a nearest node",
                str_repr(&manifold.name)
            ),
        ));
    }
    match position {
        Position::Label(label) => manifold
            .node_labels
            .iter()
            .position(|l| l == label)
            .ok_or_else(|| unknown_label(manifold, label)),
        Position::Coords(coords) => {
            let n = manifold.domain.intrinsic_dim();
            if coords.len() != n {
                return Err(CoreError::new(
                    ErrorKind::Value,
                    format!(
                        "manifold {} has intrinsic dimension {n}; position has {} coordinate(s)",
                        str_repr(&manifold.name),
                        coords.len()
                    ),
                ));
            }
            let mut best = 0;
            let mut best_distance = f64::INFINITY;
            for node in 0..manifold.node_coords.rows {
                let distance = manifold
                    .domain
                    .chordal_distance(coords, manifold.node_coords.row(node));
                if distance < best_distance {
                    best_distance = distance;
                    best = node;
                }
            }
            Ok(best)
        }
    }
}

fn tuple_repr(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().map(|v| float_repr(*v)).collect();
    if items.len() == 1 {
        format!("({},)", items[0])
    } else {
        format!("({})", items.join(", "))
    }
}

/// A push fragment's per-layer write rows and target coordinates.
pub type PushParts = (BTreeMap<usize, Matrix>, BTreeMap<usize, Vec<f64>>);

/// An affine `%` term as a rank-R push fragment per layer: `{layer: basis}`
/// and `{layer: target in it}`.
///
/// A label targets its node's per-layer coordinates. A coordinate position
/// interpolates them with the layout's cardinal RBF weights (exact at the
/// nodes, so a node's coordinates reproduce its label), checked against the
/// domain's arity; a layout with no interpolant is a `SteeringExprError`
/// advising the label form.
pub fn affine_manifold_push(manifold: &Manifold, position: &Position) -> Result<PushParts> {
    let name = &manifold.name;
    let mut weights = None;
    let mut index = 0;
    match position {
        Position::Label(_) => index = nearest_node(manifold, position)?,
        Position::Coords(coords) => {
            let n = manifold.domain.intrinsic_dim();
            if coords.len() != n {
                return Err(CoreError::new(
                    ErrorKind::ManifoldArity,
                    format!(
                        "manifold {} has a {n}-dimensional domain but the steering position has \
                         {} coordinate(s)",
                        str_repr(name),
                        coords.len()
                    ),
                ));
            }
            let w = rbf_cardinal_weights(&manifold.node_coords, coords).map_err(|error| {
                CoreError::expr(format!(
                    "manifold {}: cannot place free coord-form position {} — {}; steer by node \
                     label instead (e.g. '{name}%<label>')",
                    str_repr(name),
                    tuple_repr(coords),
                    error.message
                ))
            })?;
            weights = Some(w);
        }
    }
    let mut basis = BTreeMap::new();
    let mut coords = BTreeMap::new();
    for (layer, sub) in &manifold.layers {
        let Some(node_coords) = &sub.node_coords else {
            return Err(CoreError::expr(format!(
                "affine manifold {} layer {layer} carries no per-layer node_coords; re-fit to \
                 steer it by node label",
                str_repr(name)
            )));
        };
        basis.insert(*layer, sub.basis.clone());
        coords.insert(
            *layer,
            match &weights {
                None => node_coords.row(index).to_vec(),
                Some(w) => lift(w, node_coords),
            },
        );
    }
    Ok((basis, coords))
}

/// One stack entry as the scope-role pass sees it.
#[derive(Clone, Copy, Debug)]
pub enum ScopeEntry<'a> {
    /// A vector or projection term, by its stack key.
    Additive(&'a str),
    /// A `%` term: its manifold (when loaded), position and coefficient.
    Manifold {
        manifold: Option<&'a Manifold>,
        position: &'a Position,
        coeff: f64,
    },
    /// Anything else (ablations); it implies no role.
    Other,
}

/// The assistant role a scope's entries imply, and the notes to warn with.
///
/// Explicit `:role-<id>` variants on additive terms must agree (a conflict
/// is a `SteeringExprError`); a plain term beside one is noted, since its
/// extraction baseline was the standard assistant. Each `%` term implies
/// its nearest node's role; distinct implied roles resolve to the highest
/// `|coeff|`, noted. An explicit role beats an implied one, noted when they
/// differ. Nodes without a role abstain.
pub fn resolve_scope_role(entries: &[ScopeEntry<'_>]) -> Result<(Option<String>, Vec<String>)> {
    let mut variants: BTreeSet<String> = BTreeSet::new();
    let mut any_plain = false;
    for entry in entries {
        let ScopeEntry::Additive(scoped) = entry else {
            continue;
        };
        let (key, _) = split_layer_clause(scoped)?;
        match key.rsplit_once(':') {
            None => any_plain = true,
            Some((_, variant)) => match variant.strip_prefix("role-") {
                Some(role) => {
                    variants.insert(role.to_owned());
                }
                // `sae` variants share the standard assistant baseline.
                None => any_plain = true,
            },
        }
    }
    if variants.len() > 1 {
        let listed: Vec<String> = variants.iter().map(|v| str_repr(v)).collect();
        return Err(CoreError::expr(format!(
            "conflicting roles in expression: [{}]; all role-augmented terms must agree on role",
            listed.join(", ")
        )));
    }
    let mut notes = Vec::new();
    let mut active = variants.into_iter().next();
    if let Some(role) = &active
        && any_plain
    {
        notes.push(format!(
            "steering scope mixes plain terms with role-augmented terms (role={}); the plain \
             term's extraction baseline was the standard assistant role, not {}",
            str_repr(role),
            str_repr(role)
        ));
    }

    let mut implied_role: Option<String> = None;
    let mut implied_coeff = -1.0_f64;
    let mut disagreement = false;
    for entry in entries {
        let ScopeEntry::Manifold {
            manifold: Some(manifold),
            position,
            coeff,
        } = entry
        else {
            continue;
        };
        let implied = match nearest_node(manifold, position) {
            Ok(index) => manifold.node_roles.get(index).cloned().flatten(),
            Err(error) if error.kind == ErrorKind::Value => None,
            Err(error) => return Err(error),
        };
        let Some(implied) = implied else {
            continue;
        };
        let magnitude = coeff.abs();
        match &implied_role {
            None => {
                implied_role = Some(implied);
                implied_coeff = magnitude;
            }
            Some(current) if *current == implied => implied_coeff = implied_coeff.max(magnitude),
            Some(_) => {
                disagreement = true;
                if magnitude > implied_coeff {
                    implied_role = Some(implied);
                    implied_coeff = magnitude;
                }
            }
        }
    }
    if disagreement && let Some(role) = &implied_role {
        notes.push(format!(
            "steering scope has manifold terms implying distinct per-node roles; \
             highest-coefficient term wins (role={}, |coeff|={implied_coeff:.3}). Compose with a \
             single manifold term or align the active nodes if you want a different role.",
            str_repr(role)
        ));
    }
    match (&active, &implied_role) {
        (None, _) => active = implied_role,
        (Some(explicit), Some(implied)) if explicit != implied => notes.push(format!(
            "steering scope has an explicit role={} and a manifold term implying role={}; \
             explicit role wins, manifold-implied role ignored. Use the same role on both, or \
             drop the explicit :role-{explicit} variant to let the manifold drive.",
            str_repr(explicit),
            str_repr(implied)
        )),
        _ => {}
    }
    Ok((active, notes))
}

/// What a term is, for [`term_layers`].
#[derive(Clone, Copy, Debug)]
pub enum TermSource<'a> {
    /// A unit ablation at its own layer.
    Unit { layer: usize },
    /// An ablation of a profile fitted at these layers.
    Ablation { fitted: &'a [usize] },
    /// A `%` term.
    Manifold {
        manifold: &'a Manifold,
        position: &'a Position,
    },
    /// A vector or projected profile.
    Push {
        directions: &'a BTreeMap<usize, Vec<f64>>,
    },
}

/// Where a term acts, for the term editor's depth strip: the layers it can
/// act on, its mean-1 weight at each, and the ones its clause selects.
#[derive(Clone, Debug, PartialEq)]
pub struct TermLayers {
    pub fitted: Vec<usize>,
    pub share: Vec<f64>,
    pub layers: Vec<usize>,
}

/// A term weighed alone and unscoped, the way composition weighs it: a push
/// by its whitened displacement `‖Δ_L‖_M`, a curved `%` by its baked share,
/// an ablation evenly, a unit at its own layer. The selection is
/// [`select_term_layers`], so a clause composition would refuse raises the
/// same error.
pub fn term_layers(
    name: &str,
    source: TermSource<'_>,
    scope: &LayerScope,
    n_layers: usize,
    means: &BTreeMap<usize, Vec<f64>>,
    whitener: Option<&Whitener>,
) -> Result<TermLayers> {
    let (fitted, raw): (Vec<usize>, BTreeMap<usize, f64>) = match source {
        TermSource::Unit { layer } => {
            return Ok(TermLayers {
                fitted: vec![layer],
                share: vec![1.0],
                layers: vec![layer],
            });
        }
        TermSource::Ablation { fitted } => {
            let mut fitted = fitted.to_vec();
            fitted.sort_unstable();
            fitted.dedup();
            let raw = fitted.iter().map(|l| (*l, 1.0)).collect();
            (fitted, raw)
        }
        TermSource::Manifold { manifold, position } => {
            let fitted: Vec<usize> = manifold.layers.keys().copied().collect();
            let affine = manifold
                .layers
                .values()
                .next()
                .is_some_and(|s| s.is_affine());
            let raw = if affine {
                let (basis, coords) = affine_manifold_push(manifold, position)?;
                push_share(&basis, &coords, whitener)?
            } else {
                fitted
                    .iter()
                    .map(|l| (*l, manifold.shares.get(l).copied().unwrap_or(0.0)))
                    .collect()
            };
            (fitted, raw)
        }
        TermSource::Push { directions } if directions.is_empty() => (Vec::new(), BTreeMap::new()),
        TermSource::Push { directions } => {
            let fitted: Vec<usize> = directions.keys().copied().collect();
            let (bare, _) = split_layer_clause(name)?;
            let folded =
                fold_directions_to_subspace(bare, directions, means, whitener, "+", "raw")?;
            let (basis, coords) =
                affine_manifold_push(&folded, &Position::Label(folded.node_labels[0].clone()))?;
            (fitted, push_share(&basis, &coords, whitener)?)
        }
    };
    let chosen = select_term_layers(name, fitted.iter().copied(), scope, n_layers)?;
    Ok(TermLayers {
        share: mean_one(&raw, &fitted),
        layers: chosen.unwrap_or_else(|| fitted.clone()),
        fitted,
    })
}

/// A lone push's raw per-layer share, its whitened displacement
/// `‖coords·basis‖_M` (0 where it has no coordinates).
fn push_share(
    basis: &BTreeMap<usize, Matrix>,
    coords: &BTreeMap<usize, Vec<f64>>,
    whitener: Option<&Whitener>,
) -> Result<BTreeMap<usize, f64>> {
    let mut out = BTreeMap::new();
    for (layer, rows) in basis {
        let Some(c) = coords.get(layer) else {
            out.insert(*layer, 0.0);
            continue;
        };
        let delta = lift(c, rows);
        let norm = match whitener {
            Some(w) => w.mahalanobis_norms(*layer, &delta, delta.len())?[0],
            None => {
                return Err(CoreError::new(
                    ErrorKind::Whitener,
                    format!("whitener does not cover layer {layer}"),
                ));
            }
        };
        out.insert(*layer, norm);
    }
    Ok(out)
}

/// `raw` over `layers` scaled to mean 1; uniform when it carries no signal.
fn mean_one(raw: &BTreeMap<usize, f64>, layers: &[usize]) -> Vec<f64> {
    let values: Vec<f64> = layers
        .iter()
        .map(|l| raw.get(l).copied().unwrap_or(0.0).max(0.0))
        .collect();
    let total: f64 = values.iter().sum();
    if layers.is_empty() || !total.is_finite() || total <= 0.0 {
        return vec![1.0; layers.len()];
    }
    let n = layers.len() as f64;
    values.iter().map(|v| v / total * n).collect()
}
