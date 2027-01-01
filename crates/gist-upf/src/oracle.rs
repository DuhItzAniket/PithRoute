use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

use memmap2::{Mmap, MmapMut};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// Scalar fading models: one power gain per packet. None of them is a 3GPP channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FadingModel {
    /// Additive White Gaussian Noise (no small-scale fading).
    Awgn,
    /// Flat block Rayleigh fading (`|h|^2 ~ Exp(1)`).
    Rayleigh,
    /// Weighted sum of four exponential draws (`[0.50, 0.28, 0.14, 0.08]`), milder than Rayleigh.
    FourBranch,
}

/// Instantaneous wireless link state returned by a `ChannelOracle`.
#[derive(Debug, Clone, Copy)]
pub struct ChannelState {
    /// Instantaneous post-fading SNR in dB.
    pub snr_db: f32,
    /// Instantaneous fading gain relative to average SNR in dB.
    pub fading_gain_db: f32,
    /// Estimated link transport-block capacity in bytes for the current 6G slot.
    pub slot_capacity_bytes: usize,
}

/// Source of the link SNR used by the pruning policy.
pub trait ChannelOracle: Send + Sync {
    /// Query the instantaneous wireless channel state for `(session_id, seq_num)`.
    /// Must be deterministic for a fixed seed so all baselines observe identical fading traces.
    fn query_link(&self, session_id: u64, seq_num: u32) -> ChannelState;
}

/// Assumed byte budget: `ref_slot_bytes` at 10 dB, scaled with Shannon capacity. This is a tuning
/// rule for the pruning policy, not a model of a 5G slot, and no result may be derived from it.
#[inline]
pub fn shannon_slot_capacity(snr_db: f32, ref_slot_bytes: usize) -> usize {
    let snr_lin = 10.0_f32.powf(snr_db / 10.0);
    let ref_se = (1.0_f32 + 10.0_f32).log2(); // log2(1 + 10) at 10 dB reference
    let cur_se = (1.0_f32 + snr_lin).log2();
    ((ref_slot_bytes as f32) * (cur_se / ref_se)).max(256.0) as usize
}

/// Reproducible synthetic SNR source for tests and demos.
///
/// Uses a stateless hash-seeded `ChaCha8Rng` keyed on `(seed, session_id, seq_num)` so
/// concurrent async tasks and all comparison baselines experience the exact same fading
/// realization for every PDU sequence number.
#[derive(Debug, Clone, Copy)]
pub struct MockFadingOracle {
    pub base_snr_db: f32,
    pub seed: u64,
    pub model: FadingModel,
    /// Reference slot bandwidth in bytes at 10 dB SNR (used for Shannon capacity scaling).
    pub ref_slot_bytes: usize,
}

impl MockFadingOracle {
    pub fn new(base_snr_db: f32, seed: u64, rayleigh_fading: bool) -> Self {
        Self {
            base_snr_db,
            seed,
            model: if rayleigh_fading {
                FadingModel::Rayleigh
            } else {
                FadingModel::Awgn
            },
            ref_slot_bytes: 32_768,
        }
    }

    pub fn with_model(base_snr_db: f32, seed: u64, model: FadingModel) -> Self {
        Self {
            base_snr_db,
            seed,
            model,
            ref_slot_bytes: 32_768,
        }
    }

    #[inline]
    fn sample_fading_gain_db(&self, session_id: u64, seq_num: u32) -> f32 {
        if self.model == FadingModel::Awgn {
            return 0.0;
        }
        let mixed = self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ session_id.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (seq_num as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mut rng = ChaCha8Rng::seed_from_u64(mixed);

        let power_gain = match self.model {
            FadingModel::Awgn => 1.0,
            FadingModel::Rayleigh => {
                let u: f64 = rng.gen_range(1e-6_f64..1.0_f64);
                -u.ln()
            }
            FadingModel::FourBranch => {
                const TAPS: [f64; 4] = [0.50, 0.28, 0.14, 0.08];
                TAPS.iter()
                    .map(|&w| {
                        let u: f64 = rng.gen_range(1e-6_f64..1.0_f64);
                        w * (-u.ln())
                    })
                    .sum()
            }
        };

        (10.0 * power_gain.log10()).clamp(-20.0, 10.0) as f32
    }
}

impl ChannelOracle for MockFadingOracle {
    fn query_link(&self, session_id: u64, seq_num: u32) -> ChannelState {
        let fading_gain_db = self.sample_fading_gain_db(session_id, seq_num);
        let snr_db = self.base_snr_db + fading_gain_db;
        let slot_capacity_bytes = shannon_slot_capacity(snr_db, self.ref_slot_bytes);

        ChannelState {
            snr_db,
            fading_gain_db,
            slot_capacity_bytes,
        }
    }
}

/// 32-byte shared-memory slot holding the SNR of one session, written by another process.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, FromBytes, IntoBytes, Immutable, KnownLayout)]
pub struct ShmCsiSlot {
    pub session_id: u64,
    pub seq_num: u32,
    pub snr_db: f32,
    pub fading_gain_db: f32,
    pub slot_capacity_bytes: u32,
    pub generation: u64,
}

impl ShmCsiSlot {
    pub const SIZE: usize = core::mem::size_of::<Self>();
}

/// Reads [`ShmCsiSlot`] records from a memory-mapped file, indexed by `session_id % num_slots`.
/// A slot that holds another session is ignored and the fallback SNR is used.
///
/// Limitation: there is no sequence lock, so a read that overlaps a write can mix old and new
/// fields. Use it for demos only.
pub struct ShmChannelOracle {
    mmap: Mmap,
    num_slots: usize,
    fallback_snr_db: f32,
    ref_slot_bytes: usize,
}

impl ShmChannelOracle {
    /// Open an existing shared-memory CSI file mapped read-only.
    pub fn open(path: impl AsRef<Path>, fallback_snr_db: f32) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Read-only mapping of fixed-size Pod `ShmCsiSlot` records.
        let mmap = unsafe { Mmap::map(&file)? };
        let num_slots = mmap.len() / ShmCsiSlot::SIZE;
        Ok(Self {
            mmap,
            num_slots,
            fallback_snr_db,
            ref_slot_bytes: 32_768,
        })
    }

    /// Create and initialize a new shared-memory CSI backing file with `num_slots` entries.
    pub fn create_backing_file(path: impl AsRef<Path>, num_slots: usize) -> io::Result<MmapMut> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.set_len((num_slots * ShmCsiSlot::SIZE) as u64)?;
        // SAFETY: Exclusive initialization of newly created fixed-size backing file.
        let mut mmap = unsafe { MmapMut::map_mut(&file)? };
        mmap.fill(0);
        Ok(mmap)
    }

    /// Write a `ShmCsiSlot` into a mutable shared-memory mapping at `session_id % num_slots`.
    pub fn write_slot(mmap: &mut MmapMut, num_slots: usize, slot: ShmCsiSlot) {
        if num_slots == 0 {
            return;
        }
        let idx = (slot.session_id as usize) % num_slots;
        let offset = idx * ShmCsiSlot::SIZE;
        mmap[offset..offset + ShmCsiSlot::SIZE].copy_from_slice(slot.as_bytes());
    }
}

impl ChannelOracle for ShmChannelOracle {
    fn query_link(&self, session_id: u64, _seq_num: u32) -> ChannelState {
        if self.num_slots == 0 {
            return ChannelState {
                snr_db: self.fallback_snr_db,
                fading_gain_db: 0.0,
                slot_capacity_bytes: shannon_slot_capacity(
                    self.fallback_snr_db,
                    self.ref_slot_bytes,
                ),
            };
        }

        let idx = (session_id as usize) % self.num_slots;
        let offset = idx * ShmCsiSlot::SIZE;
        if let Ok((slot, _)) = ShmCsiSlot::read_from_prefix(&self.mmap[offset..]) {
            if slot.generation > 0 && slot.session_id == session_id {
                let cap = if slot.slot_capacity_bytes > 0 {
                    slot.slot_capacity_bytes as usize
                } else {
                    shannon_slot_capacity(slot.snr_db, self.ref_slot_bytes)
                };
                return ChannelState {
                    snr_db: slot.snr_db,
                    fading_gain_db: slot.fading_gain_db,
                    slot_capacity_bytes: cap,
                };
            }
        }

        ChannelState {
            snr_db: self.fallback_snr_db,
            fading_gain_db: 0.0,
            slot_capacity_bytes: shannon_slot_capacity(self.fallback_snr_db, self.ref_slot_bytes),
        }
    }
}

/// SNR source that calls `sionna_bridge.fading.get_channel_snr` in an embedded Python
/// interpreter (`--features python-oracle`). That function is a scalar model and uses no Sionna.
#[cfg(feature = "python-oracle")]
pub struct PythonOracle {
    pub base_snr_db: f32,
    pub channel_model: String,
    pub seed: u64,
    pub ref_slot_bytes: usize,
}

#[cfg(feature = "python-oracle")]
impl PythonOracle {
    pub fn new(base_snr_db: f32, channel_model: impl Into<String>, seed: u64) -> Self {
        Self {
            base_snr_db,
            channel_model: channel_model.into(),
            seed,
            ref_slot_bytes: 32_768,
        }
    }
}

#[cfg(feature = "python-oracle")]
impl ChannelOracle for PythonOracle {
    fn query_link(&self, session_id: u64, seq_num: u32) -> ChannelState {
        use pyo3::prelude::*;

        let snr_db = Python::attach(|py| -> PyResult<f32> {
            let module = py.import("sionna_bridge.fading")?;
            let val: f32 = module
                .getattr("get_channel_snr")?
                .call1((
                    session_id,
                    seq_num,
                    self.base_snr_db,
                    self.channel_model.as_str(),
                    self.seed,
                ))?
                .extract()?;
            Ok(val)
        })
        .unwrap_or(self.base_snr_db);

        let fading_gain_db = snr_db - self.base_snr_db;
        let slot_capacity_bytes = shannon_slot_capacity(snr_db, self.ref_slot_bytes);

        ChannelState {
            snr_db,
            fading_gain_db,
            slot_capacity_bytes,
        }
    }
}
