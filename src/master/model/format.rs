//! Shared JSON input and output for the CLI and Python multi-network front ends.
use super::*;
use crate::graph::ResourceKind;
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sense {
    Eq,
    Le,
    Ge,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SharedRow {
    pub sense: Sense,
    pub rhs: f64,
}
impl SharedRow {
    pub fn row(&self) -> Row {
        Row {
            sense: match self.sense {
                Sense::Eq => RowSense::Equal,
                Sense::Le => RowSense::LessEqual,
                Sense::Ge => RowSense::GreaterEqual,
            },
            rhs: self.rhs,
        }
    }
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Resource {
    #[serde(default = "disposable")]
    pub kind: String,
    #[serde(default)]
    pub initial: Option<f64>,
    /// One [lower, upper] pair per vertex; None uses Graph defaults.
    #[serde(default)]
    pub bounds: Option<Vec<[f64; 2]>>,
    /// Optional disjoint service-start windows per vertex (null uses bounds).
    #[cfg(feature = "multi-time-windows")]
    #[serde(default)]
    pub time_windows: Option<Vec<Option<Vec<[f64; 2]>>>>,
}
fn disposable() -> String {
    "disposable".into()
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Arc {
    pub tail: usize,
    pub head: usize,
    pub cost: f64,
    #[serde(default)]
    pub consumption: Vec<f64>,
    #[serde(default)]
    pub bounds: Vec<Option<[f64; 2]>>,
    #[serde(default)]
    pub entries: Vec<(usize, f64)>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PricingNetwork {
    pub id: i32,
    pub vertices: usize,
    #[serde(deserialize_with = "multiplicity_bounds")]
    pub multiplicity: [f64; 2],
    #[serde(default)]
    pub source: usize,
    #[serde(default)]
    pub sink: Option<usize>,
    #[serde(default)]
    pub resources: Vec<Resource>,
    #[serde(default)]
    pub coupled_resources: Vec<crate::graph::coupled::CoupledResource>,
    /// Pairs of (slope-paired coupled resource index, scalar base resource index).
    /// The scalar vertex and arc bounds determine per-arc waiting windows.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paired_waiting_base_resources: Vec<(usize, usize)>,
    /// Exact prepared machine operands, keyed by coupled resource index.
    /// Each vector uses the original physical arc insertion order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paired_machine_inputs: Vec<(usize, Vec<crate::graph::coupled::PreparedMachineArc>)>,
    /// Prepared dependent root vectors, keyed by coupled resource index.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_machine_roots"
    )]
    pub paired_machine_roots: Vec<(usize, crate::graph::coupled::PreparedSlopeFunction)>,
    /// Explicit terminal base bounds for backward machine roots.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paired_machine_terminal_bounds: Vec<(usize, [f64; 2])>,
    /// Original per-arc waiting coefficients for prepared machine inputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paired_machine_waiting_rates: Vec<(usize, Vec<f64>)>,
    /// Unprepared front-program functions in physical arc order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paired_front_programs: Vec<PairedFrontProgram>,
    /// Graph-level resource costs.
    /// A resource bound to an original variable gets its cost from that variable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coupled_objective_coefficients: Vec<(usize, f64)>,
    /// Optional owner registration input bounds, not path windows or shared rows.
    /// Null endpoints mean unbounded. Omission supplies no bound parity claim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paired_owner_registration_bounds: Vec<(usize, [Option<f64>; 2])>,
    /// Explicitly use the computed-front program as the feasibility
    /// domain for FrontAlgebra resources; paired programs always use this domain.
    #[serde(default)]
    pub front_program_domain: bool,
    /// Integer-route domain; bounded walks require an explicit finite arc cap.
    #[serde(default)]
    pub route_domain: crate::graph::RouteDomain,
    #[serde(default)]
    pub elementary: bool,
    pub arcs: Vec<Arc>,
    #[serde(default)]
    pub route_entries: Vec<(usize, f64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub activity_entries: Vec<AccumulatedActivityEntry>,
    #[serde(default)]
    pub ng: Option<Vec<Vec<usize>>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "encoding", rename_all = "snake_case", deny_unknown_fields)]
pub enum FrontProgramFunction {
    Affine {
        intercept: f64,
        slope: f64,
    },
    Vector {
        #[serde(
            deserialize_with = "crate::graph::coupled::descriptor::deserialize_machine_function"
        )]
        function: crate::graph::coupled::PreparedSlopeFunction,
    },
}

impl FrontProgramFunction {
    fn input(&self) -> Result<crate::graph::coupled::descriptor::MachineRootInput<'_>> {
        use crate::graph::coupled::descriptor::{MachineRootInput, RawAffine};
        Ok(match self {
            Self::Affine { intercept, slope } => MachineRootInput::Affine(
                RawAffine::new(*intercept, *slope).map_err(|error| invalid(error.to_string()))?,
            ),
            Self::Vector { function } => MachineRootInput::Vector(function),
        })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrontProgramArc {
    pub tail_bounds: [f64; 2],
    pub waiting_bounds: [f64; 2],
    pub waiting_rate: f64,
    #[serde(deserialize_with = "crate::graph::coupled::descriptor::deserialize_machine_function")]
    pub base: crate::graph::coupled::PreparedSlopeFunction,
    pub dependent: FrontProgramFunction,
    pub dependent_lower: FrontProgramFunction,
    pub dependent_upper: FrontProgramFunction,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PairedFrontProgram {
    pub resource: usize,
    pub source_bounds: [f64; 2],
    pub terminal_bounds: [f64; 2],
    /// Complete paired-base vertex windows, including vertices without outgoing
    /// arcs, in original vertex order. Supplied preparation windows must agree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertex_bounds: Option<Vec<[f64; 2]>>,
    pub root: FrontProgramFunction,
    pub arcs: Vec<FrontProgramArc>,
}

fn deserialize_machine_roots<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<(usize, crate::graph::coupled::PreparedSlopeFunction)>, D::Error> {
    #[derive(serde::Deserialize)]
    struct MachineFunction(
        #[serde(
            deserialize_with = "crate::graph::coupled::descriptor::deserialize_machine_function"
        )]
        crate::graph::coupled::PreparedSlopeFunction,
    );
    let roots = <Vec<(usize, MachineFunction)> as serde::Deserialize>::deserialize(deserializer)?;
    Ok(roots
        .into_iter()
        .map(|(index, root)| (index, root.0))
        .collect())
}

fn multiplicity_bounds<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<[f64; 2], D::Error> {
    let [lower, upper] = <[Option<f64>; 2]>::deserialize(deserializer)?;
    let lower =
        lower.ok_or_else(|| serde::de::Error::custom("multiplicity lower bound must be finite"))?;
    Ok([lower, upper.unwrap_or(f64::INFINITY)])
}

fn pricing_collection<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<PricingNetwork>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Input {
        One(Box<PricingNetwork>),
        Many(Vec<PricingNetwork>),
    }
    Ok(match Input::deserialize(deserializer)? {
        Input::One(network) => vec![*network],
        Input::Many(networks) => networks,
    })
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pricing_variables: Vec<OriginalPricingVariable>,
    #[serde(default)]
    pub rows: Vec<SharedRow>,
    #[serde(deserialize_with = "pricing_collection")]
    pub networks: Vec<PricingNetwork>,
}
impl Model {
    pub fn from_json(text: &str) -> Result<Self> {
        let network_model = |networks| Self {
            networks,
            rows: Vec::new(),
            pricing_variables: Vec::new(),
        };
        let parsed = if text.trim_start().starts_with('[') {
            serde_json::from_str(text).map(network_model)
        } else {
            serde_json::from_str(text)
                .or_else(|_| serde_json::from_str(text).map(|network| network_model(vec![network])))
        };
        if let Ok(model) = parsed {
            return Ok(model);
        }

        // Preserve the value-based reader's last-key-wins behavior and errors
        // when a document cannot be decoded directly.
        let input: serde_json::Value =
            serde_json::from_str(text).map_err(|e| invalid(format!("network model JSON: {e}")))?;
        let input = if input.is_array()
            || input
                .as_object()
                .is_some_and(|object| !object.contains_key("networks"))
        {
            serde_json::Value::Object([("networks".to_owned(), input)].into_iter().collect())
        } else {
            input
        };
        serde_json::from_value(input).map_err(|e| invalid(format!("network model JSON: {e}")))
    }
    pub fn problem<const D: usize>(self) -> Result<Problem<D>> {
        self.compile().map(|(problem, _)| problem)
    }
    /// Compile original variable associations exactly once and retain identity.
    pub fn compile<const D: usize>(mut self) -> Result<(Problem<D>, PricingVariableRegistry)> {
        let variables = std::mem::take(&mut self.pricing_variables);
        for network in &self.networks {
            if network
                .coupled_objective_coefficients
                .iter()
                .any(|&(resource, _)| {
                    variables.iter().any(|variable| {
                        variable.network == network.id
                            && variable.accumulated_resource == Some(resource)
                    })
                })
            {
                return Err(invalid("a coupled resource cost must be declared either on its original pricing variable or on the network, not both"));
            }
        }
        compile_pricing_variables(self.physical_problem()?, &variables)
    }
    fn physical_problem<const D: usize>(self) -> Result<Problem<D>> {
        let networks = self
            .networks
            .into_iter()
            .map(compilation::network)
            .collect::<Result<_>>()?;
        let problem = Problem {
            rows: self.rows.iter().map(SharedRow::row).collect(),
            networks,
        };
        problem.validate()?;
        Ok(problem)
    }
}

mod compilation;
mod options;
mod result;

pub use options::SolveOptions;
pub use result::{FeasibilityResult, OriginalVariableResult, RouteResult, SolveResult};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AddRow {
    #[serde(default)]
    pub dynamic: bool,
    pub row: SharedRow,
    pub coefficients: Vec<Coefficients>,
    #[serde(default)]
    pub activities: Vec<AccumulatedActivityCoefficients>,
}

/// The same owned grouped-resource restriction used by Rust, CLI and Python.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceGroupRestriction {
    pub packing_row: usize,
    pub resource: usize,
    pub threshold: f64,
    pub upper: bool,
    pub members: Vec<ResourceGroupMember>,
}
impl ResourceGroupRestriction {
    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|e| invalid(format!("resource group JSON: {e}")))
    }
    pub fn apply<const D: usize>(&self, node: &NodeSnapshot<D>) -> Result<NodeSnapshot<D>> {
        node.with_resource_group_branch(
            self.packing_row,
            self.resource,
            self.threshold,
            self.upper,
            &self.members,
        )
    }
}
impl AddRow {
    /// Apply one owned row request through the common node lifecycle.
    pub fn apply<const D: usize>(self, node: &NodeSnapshot<D>) -> Result<NodeSnapshot<D>> {
        let shared = node.state.shared_rows.len();
        let coefficients = self
            .coefficients
            .into_iter()
            .map(Into::into)
            .collect::<Vec<_>>();
        let mut child = if self.dynamic {
            node.with_dynamic_row(self.row.row(), &coefficients)?
        } else {
            node.with_row(self.row.row(), &coefficients)?
        };
        if self.activities.is_empty() {
            return Ok(child);
        }
        super::activity_rows::install(&mut child.state, shared, &self.activities)?;
        super::nonlinear::refresh_row(child, shared)
    }
    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|e| invalid(format!("network row JSON: {e}")))
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coefficients {
    pub network: i32,
    pub arcs: Vec<f64>,
    #[serde(default)]
    pub per_route: f64,
}
impl From<Coefficients> for RowCoefficients {
    fn from(c: Coefficients) -> Self {
        Self {
            network: c.network,
            arcs: c.arcs,
            per_route: c.per_route,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/master/model/format/tests.rs"]
mod tests;
