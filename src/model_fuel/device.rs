// SPDX-License-Identifier: MIT OR Apache-2.0
//! Where the Fuel path's device is chosen — and the only place it is.
//!
//! `generate.rs` originally hardcoded `Device::cpu()`. Spreading that choice
//! across the loader, the session and the runner is how a model and its KV
//! cache end up on different devices, which fails deep inside `realize` as a
//! confusing byte-count error rather than at the point of the mistake.
//!
//! # Selecting a device (ROADMAP F10 L2)
//!
//! `LIGHTBULB_DEVICE` is `auto` (the default), `cpu`, `cuda:<n>`, or a
//! case-insensitive substring of a device name (`p40`). The list of devices
//! comes from Fuel's own inventory (`fuel_hardware::probe::ProbeReport`), never
//! from an OS probe of ours. `LIGHTBULB_CUDA_DEVICE_INDEX` still works and means
//! `cuda:<n>`; setting both is an error.
//!
//! * `auto` with no accelerator is the CPU; with one it is that one; with
//!   several it is the one with the most **total** memory (lowest index on a
//!   tie), the runners-up are logged. Total, not free: Fuel's inventory has no
//!   free-bytes figure yet, and a choice that depended on free memory would
//!   differ between the several calls a model load makes. The preflight still
//!   refuses a model that does not fit the chosen card.
//! * An explicit selector that names a device that is not there is an error,
//!   never a CPU fallback: "you asked for the P40 and it is missing" must not
//!   quietly become a slow CPU run. Only `auto` falls back.
//! * CUDA devices are listed with the `fuel-cuda` feature, Vulkan devices with
//!   the `vulkan` feature. ROCm waits on Fuel exposing it.
//! * **Vulkan is used only when asked for**: `auto` never chooses it, so a build
//!   with the feature serves where it served before. A card both backends list
//!   is taken as CUDA when it is named.

use anyhow::{Result, bail};
use fuel::Device;

/// One accelerator Fuel reports, as far as selection needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Backend name as Fuel spells it (`"cuda"`).
    pub backend: String,
    /// Ordinal within the backend.
    pub index: u32,
    /// Driver-reported name, for example `NVIDIA Tesla P40`.
    pub name: String,
    /// Total memory in bytes; 0 when Fuel could not say.
    pub total_bytes: u64,
}

impl DeviceInfo {
    fn label(&self) -> String {
        format!(
            "{}:{} {} ({} MiB)",
            self.backend,
            self.index,
            self.name,
            self.total_bytes >> 20
        )
    }
}

/// What `LIGHTBULB_DEVICE` asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selector {
    /// `auto` or empty: choose among the listed devices.
    Auto,
    /// `cpu`.
    Cpu,
    /// `<backend>:<index>`.
    Index {
        /// `cuda` or `vulkan`, in lower case.
        backend: String,
        /// Device index within that backend.
        index: u32,
    },
    /// A case-insensitive substring of a device name.
    Name(String),
}

impl Selector {
    /// Parse one selector string. Empty means `auto`.
    pub fn parse(raw: &str) -> Selector {
        let s = raw.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("auto") {
            return Selector::Auto;
        }
        if s.eq_ignore_ascii_case("cpu") {
            return Selector::Cpu;
        }
        if let Some((backend, index)) = s.split_once(':')
            && ["cuda", "vulkan"].contains(&backend.to_ascii_lowercase().as_str())
            && let Ok(index) = index.trim().parse::<u32>()
        {
            return Selector::Index {
                backend: backend.to_ascii_lowercase(),
                index,
            };
        }
        Selector::Name(s.to_string())
    }

    /// Combine the two environment variables. Both set is an error; the legacy
    /// `LIGHTBULB_CUDA_DEVICE_INDEX` must be a whole number and means
    /// `cuda:<n>` (it used to read garbage as 0, which chose a different card
    /// from the one asked for).
    pub fn from_env_values(device: Option<&str>, cuda_index: Option<&str>) -> Result<Selector> {
        match (device, cuda_index) {
            (Some(_), Some(_)) => bail!(
                "both LIGHTBULB_DEVICE and LIGHTBULB_CUDA_DEVICE_INDEX are set; \
                 use LIGHTBULB_DEVICE alone (LIGHTBULB_CUDA_DEVICE_INDEX=n means \
                 LIGHTBULB_DEVICE=cuda:n)"
            ),
            (Some(d), None) => Ok(Selector::parse(d)),
            (None, Some(i)) => match i.trim().parse::<u32>() {
                Ok(index) => Ok(Selector::Index {
                    backend: "cuda".into(),
                    index,
                }),
                Err(_) => bail!(
                    "LIGHTBULB_CUDA_DEVICE_INDEX={i:?} is not a whole number; \
                     refusing to guess a different card"
                ),
            },
            (None, None) => Ok(Selector::Auto),
        }
    }

    /// Read the two environment variables, fresh on each call (a model load
    /// reads them; nothing caches the answer).
    pub fn from_env() -> Result<Selector> {
        Self::from_env_values(
            std::env::var("LIGHTBULB_DEVICE").ok().as_deref(),
            std::env::var("LIGHTBULB_CUDA_DEVICE_INDEX").ok().as_deref(),
        )
    }
}

/// The outcome of [`choose`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Choice {
    /// Run on the CPU.
    Cpu,
    /// Run on an accelerator.
    Accelerator {
        /// Backend the device belongs to.
        backend: String,
        /// Device index within that backend.
        index: u32,
    },
}

fn list(infos: &[DeviceInfo]) -> String {
    if infos.is_empty() {
        "none (CUDA devices need the `fuel-cuda` feature, Vulkan devices the `vulkan` feature)"
            .into()
    } else {
        infos
            .iter()
            .map(DeviceInfo::label)
            .collect::<Vec<_>>()
            .join("; ")
    }
}

fn accelerator(d: &DeviceInfo) -> Choice {
    Choice::Accelerator {
        backend: d.backend.clone(),
        index: d.index,
    }
}

/// `auto`: the CUDA card with the most total memory, the lowest index on a tie.
fn choose_auto(infos: &[DeviceInfo]) -> Choice {
    let infos: Vec<&DeviceInfo> = infos.iter().filter(|d| d.backend != "vulkan").collect();
    let best = infos
        .iter()
        .copied()
        .max_by_key(|d| (d.total_bytes, std::cmp::Reverse(d.index)));
    let Some(d) = best else {
        return Choice::Cpu;
    };
    if infos.len() > 1 {
        let others: Vec<_> = infos
            .iter()
            .filter(|o| **o != d)
            .map(|o| o.label())
            .collect();
        tracing::info!(
            "model_fuel: auto chose {} by total memory over {}",
            d.label(),
            others.join("; ")
        );
    }
    accelerator(d)
}

/// A device named by a substring of its name; ambiguity is an error. When both
/// backends list a match, only the CUDA entries are considered.
fn choose_by_name(infos: &[DeviceInfo], needle: &str) -> Result<Choice> {
    let needle_lc = needle.to_lowercase();
    let mut hits: Vec<&DeviceInfo> = infos
        .iter()
        .filter(|d| d.name.to_lowercase().contains(&needle_lc))
        .collect();
    if hits.iter().any(|d| d.backend == "cuda") {
        hits.retain(|d| d.backend == "cuda");
    }
    match hits.as_slice() {
        [d] => Ok(accelerator(d)),
        [] => bail!(
            "LIGHTBULB_DEVICE={needle:?} matches no device name. Devices: {}",
            list(infos)
        ),
        many => bail!(
            "LIGHTBULB_DEVICE={needle:?} matches {} devices; name one with \
             `<backend>:<index>`: {}",
            many.len(),
            many.iter()
                .map(|d| d.label())
                .collect::<Vec<_>>()
                .join("; ")
        ),
    }
}

/// Pick a device from `infos` for `selector`. Pure: no hardware is touched.
///
/// `auto` is the only selector that falls back to the CPU.
pub fn choose(infos: &[DeviceInfo], selector: &Selector) -> Result<Choice> {
    match selector {
        Selector::Cpu => Ok(Choice::Cpu),
        Selector::Auto => Ok(choose_auto(infos)),
        Selector::Index { backend, index } => {
            match infos
                .iter()
                .find(|d| d.backend == *backend && d.index == *index)
            {
                Some(d) => Ok(accelerator(d)),
                None => bail!(
                    "LIGHTBULB_DEVICE asked for {backend}:{index}, which is not present. \
                     Devices: {}",
                    list(infos)
                ),
            }
        }
        Selector::Name(needle) => choose_by_name(infos, needle),
    }
}

/// The accelerators this build can open, from Fuel's inventory.
#[cfg(any(feature = "fuel-cuda", feature = "vulkan"))]
pub fn enumerate() -> Vec<DeviceInfo> {
    fuel_hardware::probe::ProbeReport::probe_all()
        .devices
        .into_iter()
        .filter(|d| {
            let backend = d.backend.as_str();
            (cfg!(feature = "fuel-cuda") && backend == "cuda")
                || (cfg!(feature = "vulkan") && backend == "vulkan")
        })
        .map(|d| DeviceInfo {
            backend: d.backend.as_str().to_string(),
            index: d.device_index,
            name: d.hardware_sku,
            total_bytes: d.total_memory_bytes,
        })
        .collect()
}

/// With neither accelerator feature there is nothing but the CPU to open.
#[cfg(not(any(feature = "fuel-cuda", feature = "vulkan")))]
pub fn enumerate() -> Vec<DeviceInfo> {
    Vec::new()
}

/// How many CUDA devices (each a NEW CUDA context in Fuel) this process has opened. Counted at the two places that call
/// `CudaDevice::new`: the model-load device selection and the embedder. `0` on a build without `fuel-cuda`, and on a CPU
/// run. It exists to MEASURE the "distinct contexts" the baracuda cuBLAS pool keys on (ROADMAP B18);
/// nothing reads it in serving.
static CUDA_DEVICES_OPENED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Count one `CudaDevice::new` that succeeded.
pub(crate) fn note_cuda_device_opened() {
    CUDA_DEVICES_OPENED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// CUDA devices opened by this process so far (successful `CudaDevice::new` calls). The memory-pool
/// handle's own context (`device_pool`) is not a device open and is not counted.
pub fn cuda_devices_opened() -> usize {
    CUDA_DEVICES_OPENED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The Vulkan device `index`, opened once per process: tensors made on two
/// separately opened backends cannot be mixed, and selection runs several times
/// in one model load.
///
/// It is refused unless a tensor can be made on it. Without this check, on a Fuel that cannot, a
/// model "loads" and then every request fails (seen with Fuel 0.91.0).
#[cfg(feature = "vulkan")]
fn open_vulkan(index: u32) -> Result<Device> {
    use fuel_vulkan_backend::{DeviceSelection, VulkanBackend};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, PoisonError};

    static OPENED: Mutex<Option<HashMap<u32, Arc<VulkanBackend>>>> = Mutex::new(None);
    let mut guard = OPENED.lock().unwrap_or_else(PoisonError::into_inner);
    let opened = guard.get_or_insert_with(HashMap::new);
    if let Some(b) = opened.get(&index) {
        return Ok(Device::from(Arc::clone(b)));
    }
    let backend = Arc::new(
        VulkanBackend::with_selection(DeviceSelection::Index(index as usize))
            .map_err(|e| anyhow::anyhow!("Vulkan device {index} could not be opened: {e}"))?,
    );
    let dev = Device::from(Arc::clone(&backend));
    require_tensors(&dev)
        .map_err(|e| anyhow::anyhow!("Vulkan device {index} cannot serve with this Fuel: {e}"))?;
    opened.insert(index, backend);
    tracing::info!("model_fuel: Vulkan device {index} selected");
    Ok(dev)
}

/// Whether a tensor can be made from host data on `dev`, which every model load needs.
#[cfg(feature = "vulkan")]
fn require_tensors(dev: &Device) -> Result<()> {
    fuel::lazy::Tensor::from_f32(vec![0.0f32], (1usize, 1usize), dev)
        .map(drop)
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// The device the last successful selection chose (`"cpu"`, `"cuda:<n>"` or `"vulkan:<n>"`).
static CHOSEN: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn record_chosen(label: String) {
    if let Ok(mut g) = CHOSEN.lock() {
        *g = Some(label);
    }
}

/// What this process selected, so a run can PROVE its device (`/v1/models`
/// reports it). `None` until a model load has selected one.
pub fn chosen() -> Option<String> {
    CHOSEN.lock().ok().and_then(|g| g.clone())
}

/// The device this build serves on, or why the requested one cannot be used.
///
/// An invalid or absent explicit selector is an error here; `auto` (the
/// default) falls back to the CPU when no accelerator is usable. The engine
/// calls this before a load, so a bad `LIGHTBULB_DEVICE` stops the load with a
/// message rather than serving on the wrong device.
pub fn try_select() -> Result<Device> {
    let selector = Selector::from_env()?;
    let infos = enumerate();
    let choice = choose(&infos, &selector)?;
    open(choice, &selector)
}

fn open(choice: Choice, selector: &Selector) -> Result<Device> {
    if let Choice::Accelerator { backend, index } = choice {
        match backend.as_str() {
            #[cfg(feature = "fuel-cuda")]
            "cuda" => match fuel_cuda_backend::CudaDevice::new(index as usize) {
                Ok(d) => {
                    note_cuda_device_opened();
                    tracing::info!("model_fuel: CUDA device {index} selected");
                    record_chosen(format!("cuda:{index}"));
                    // The release handle is made HERE, at selection, before any model
                    // loads: its context needs VRAM, and after an eviction the card may
                    // have none to spare (see `device_pool`). A failure must not stop
                    // serving; it only means a later unload cannot return memory to the OS.
                    if let Err(e) = super::device_pool::init(index) {
                        tracing::warn!(
                            "model_fuel: no device-memory release handle ({e:#}); unloading a model will not return its memory to the OS"
                        );
                    }
                    return Ok(Device::from(d));
                }
                Err(e) if *selector == Selector::Auto => {
                    tracing::warn!(
                        "model_fuel: `fuel-cuda` is enabled but CUDA device {index} is \
                         unavailable ({e:?}); falling back to CPU"
                    );
                }
                Err(e) => bail!("CUDA device {index} could not be opened: {e:?}"),
            },
            // Only an explicit selector reaches this arm (`choose_auto` skips
            // Vulkan), so a failure is an error and never a CPU run.
            #[cfg(feature = "vulkan")]
            "vulkan" => {
                let dev = open_vulkan(index)?;
                record_chosen(format!("vulkan:{index}"));
                return Ok(dev);
            }
            other => bail!(
                "{other}:{index} was chosen by {selector:?} but this build cannot open {other}"
            ),
        }
    }
    tracing::info!("model_fuel: CPU selected");
    record_chosen("cpu".to_string());
    Ok(Device::cpu())
}

/// The device this build serves on, for the few callers that cannot return an
/// error (`main`'s memory-budget probe, tests).
///
/// **It never turns a failure into the CPU.** It used to: an unusable explicit
/// `LIGHTBULB_DEVICE` (say `cuda:0` on a box where the card cannot be opened) was
/// logged as an error and the CPU returned, so a run that asked for the GPU
/// quietly measured the CPU. A bad explicit selector now panics with the reason.
/// `auto` (no variable) still falls back to the CPU, inside [`try_select`]'s
/// `open`, where the fallback is logged and the chosen device recorded
/// ([`chosen`]). Loaders use [`try_select`] and propagate the error instead.
pub fn select() -> Device {
    unwrap_selected(try_select())
}

/// The failure arm of [`select`], separate so a test can reach it without
/// setting a process environment variable.
fn unwrap_selected(r: Result<Device>) -> Device {
    match r {
        Ok(d) => d,
        Err(e) => {
            panic!("model_fuel: device selection failed, refusing to fall back to the CPU: {e:#}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(backend: &str, index: u32, name: &str, mib: u64) -> DeviceInfo {
        DeviceInfo {
            backend: backend.into(),
            index,
            name: name.into(),
            total_bytes: mib << 20,
        }
    }

    /// An explicit selector that cannot be honoured must not become the CPU (it did,
    /// until 0.23.32, which let a run that asked for `cuda:0` measure the CPU).
    #[test]
    #[should_panic(expected = "refusing to fall back to the CPU")]
    fn select_never_hides_a_failed_selection_behind_the_cpu() {
        let _ = unwrap_selected(Err(anyhow::anyhow!(
            "asked for cuda:7, which is not present"
        )));
    }

    /// Control for the test above: a successful selection passes through unchanged.
    #[test]
    fn unwrap_selected_passes_a_device_through() {
        let _ = unwrap_selected(Ok(Device::cpu()));
    }

    /// The same refusal one step earlier: an explicit absent index is an error from
    /// `choose`, never a CPU choice (only `auto` falls back).
    #[test]
    fn an_explicit_absent_device_is_refused_by_choose() {
        let sel = Selector::Index {
            backend: "cuda".into(),
            index: 7,
        };
        assert!(choose(&rig(), &sel).is_err());
        assert_eq!(choose(&[], &Selector::Auto).unwrap(), Choice::Cpu);
    }

    /// CireSnave's CUDA cards as the driver names them.
    fn rig() -> Vec<DeviceInfo> {
        vec![
            info("cuda", 0, "NVIDIA GeForce RTX 4060", 8188),
            info("cuda", 1, "Tesla P40", 24576),
        ]
    }

    fn acc(index: u32) -> Choice {
        Choice::Accelerator {
            backend: "cuda".into(),
            index,
        }
    }

    #[test]
    fn selector_spellings_parse() {
        assert_eq!(Selector::parse(""), Selector::Auto);
        assert_eq!(Selector::parse(" AUTO "), Selector::Auto);
        assert_eq!(Selector::parse("CPU"), Selector::Cpu);
        assert_eq!(
            Selector::parse("cuda:1"),
            Selector::Index {
                backend: "cuda".into(),
                index: 1
            }
        );
        assert_eq!(Selector::parse("p40"), Selector::Name("p40".into()));
        // Not an index: the backend is unknown or the ordinal is not a number.
        assert_eq!(Selector::parse("foo:1"), Selector::Name("foo:1".into()));
        assert_eq!(Selector::parse("cuda:x"), Selector::Name("cuda:x".into()));
    }

    #[test]
    fn both_variables_set_is_an_error_and_the_legacy_one_means_cuda_n() {
        assert!(Selector::from_env_values(Some("cpu"), Some("1")).is_err());
        assert_eq!(
            Selector::from_env_values(None, Some(" 1 ")).unwrap(),
            Selector::Index {
                backend: "cuda".into(),
                index: 1
            }
        );
        assert_eq!(
            Selector::from_env_values(Some("p40"), None).unwrap(),
            Selector::Name("p40".into())
        );
        assert_eq!(
            Selector::from_env_values(None, None).unwrap(),
            Selector::Auto
        );
        // Garbage used to read as 0 and choose a different card.
        assert!(Selector::from_env_values(None, Some("one")).is_err());
    }

    #[test]
    fn auto_takes_the_card_with_the_most_total_memory_not_the_first() {
        // The P40 is index 1; "first" would pick the 4060.
        assert_eq!(choose(&rig(), &Selector::Auto).unwrap(), acc(1));
        let mut rev = rig();
        rev.reverse();
        assert_eq!(choose(&rev, &Selector::Auto).unwrap(), acc(1));
    }

    #[test]
    fn auto_breaks_a_tie_on_the_lowest_index_and_with_no_card_is_the_cpu() {
        let twins = vec![
            info("cuda", 3, "Tesla P40", 24576),
            info("cuda", 2, "Tesla P40", 24576),
        ];
        assert_eq!(choose(&twins, &Selector::Auto).unwrap(), acc(2));
        assert_eq!(choose(&[], &Selector::Auto).unwrap(), Choice::Cpu);
        assert_eq!(
            choose(&[info("cuda", 0, "x", 0)], &Selector::Auto).unwrap(),
            acc(0)
        );
    }

    #[test]
    fn cpu_is_always_available() {
        assert_eq!(choose(&rig(), &Selector::Cpu).unwrap(), Choice::Cpu);
        assert_eq!(choose(&[], &Selector::Cpu).unwrap(), Choice::Cpu);
    }

    #[test]
    fn a_name_substring_picks_one_card_ignoring_case() {
        assert_eq!(choose(&rig(), &Selector::parse("p40")).unwrap(), acc(1));
        assert_eq!(choose(&rig(), &Selector::parse("4060")).unwrap(), acc(0));
    }

    #[test]
    fn an_ambiguous_name_names_the_candidates_and_never_takes_the_first() {
        // Control: on the rig only the 4060's name says "NVIDIA", so one card matches.
        assert_eq!(choose(&rig(), &Selector::parse("nvidia")).unwrap(), acc(0));
        let both = vec![
            info("cuda", 0, "NVIDIA Tesla P40", 24576),
            info("cuda", 1, "NVIDIA GeForce RTX 4060", 8188),
        ];
        let e = choose(&both, &Selector::parse("nvidia"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("matches 2 devices"), "{e}");
        assert!(e.contains("cuda:0") && e.contains("cuda:1"), "{e}");
    }

    #[test]
    fn an_absent_explicit_device_is_an_error_listing_what_exists() {
        let e = choose(&rig(), &Selector::parse("cuda:5"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("cuda:5") && e.contains("Tesla P40"), "{e}");
        let e = choose(&rig(), &Selector::parse("mi50"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("matches no device name"), "{e}");
        // No CPU fallback for an explicit request, even with no devices at all.
        assert!(choose(&[], &Selector::parse("cuda:0")).is_err());
        assert!(choose(&[], &Selector::parse("p40")).is_err());
    }

    #[test]
    fn index_selection_matches_the_backend_as_well_as_the_ordinal() {
        let mixed = vec![
            info("cuda", 0, "Tesla P40", 24576),
            info("vulkan", 0, "Radeon VII", 16384),
        ];
        assert_eq!(choose(&mixed, &Selector::parse("cuda:0")).unwrap(), acc(0));
        assert_eq!(
            choose(&mixed, &Selector::parse("vulkan:0")).unwrap(),
            Choice::Accelerator {
                backend: "vulkan".into(),
                index: 0
            }
        );
    }

    #[test]
    fn auto_never_chooses_vulkan_even_when_it_has_the_most_memory() {
        let mixed = vec![
            info("vulkan", 0, "big", 32768),
            info("cuda", 0, "small", 8192),
        ];
        assert_eq!(choose(&mixed, &Selector::Auto).unwrap(), acc(0));
        assert_eq!(choose(&mixed[..1], &Selector::Auto).unwrap(), Choice::Cpu);
        // Control: the same card is chosen when it is asked for.
        assert_eq!(
            choose(&mixed, &Selector::parse("big")).unwrap(),
            Choice::Accelerator {
                backend: "vulkan".into(),
                index: 0
            }
        );
    }

    #[test]
    fn a_name_both_backends_list_is_the_cuda_one() {
        let both = vec![
            info("vulkan", 1, "Tesla P40", 24576),
            info("cuda", 0, "Tesla P40", 24576),
        ];
        assert_eq!(choose(&both, &Selector::parse("p40")).unwrap(), acc(0));
        // Two cards of one backend are still ambiguous.
        let twins = vec![
            info("vulkan", 0, "Tesla P40", 24576),
            info("vulkan", 1, "Tesla P40", 24576),
        ];
        assert!(choose(&twins, &Selector::parse("p40")).is_err());
    }

    /// `select()` returns a usable device and does not panic.
    ///
    /// Deliberately weak on WHICH device — that depends on features and
    /// hardware. The claim under test is that selection is total: there is no
    /// build configuration in which it fails to produce one.
    #[test]
    fn select_returns_a_usable_device() {
        let dev = super::select();
        // Realizing a trivial graph proves the device is not merely
        // constructed but actually drivable.
        let a = fuel::lazy::Tensor::from_f32(vec![2.0, 3.0], (1usize, 2usize), &dev)
            .expect("from_f32: graph build");
        let w = a
            .const_f32_like(vec![1.0, 0.0, 0.0, 1.0], (2usize, 2usize))
            .expect("const_f32_like: graph build");
        let y = a.matmul(&w).expect("matmul on the selected device");
        assert_eq!(y.realize_f32(), vec![2.0, 3.0]);
    }

    /// The counter the context-count harness reads: each noted open adds one (other tests in this process may also select
    /// a device, so it asserts "at least").
    #[test]
    fn the_cuda_device_counter_counts_a_noted_open() {
        let before = cuda_devices_opened();
        note_cuda_device_opened();
        assert!(cuda_devices_opened() > before);
    }
}
