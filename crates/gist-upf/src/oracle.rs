use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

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

/// Abstraction over real-time wireless CSI/SNR providers (mock Rayleigh trace or NVIDIA Sionna).
pub trait ChannelOracle: Send + Sync {
    /// Query the instantaneous wireless channel state for `(session_id, seq_num)`.
    /// Must be deterministic for a fixed seed so all baselines observe identical fading traces.
    fn query_link(&self, session_id: u64, seq_num: u32) -> ChannelState;
}

/// Reproducible Rayleigh fading + AWGN channel oracle for fast Rust-native evaluation.
///
/// Uses a stateless hash-seeded `ChaCha8Rng` keyed on `(seed, session_id, seq_num)` so
/// concurrent async tasks and all comparison baselines experience the exact same fading
/// realization for every PDU sequence number.
#[derive(Debug, Clone, Copy)]
pub struct MockFadingOracle {
    pub base_snr_db: f32,
    pub seed: u64,
    /// Enable Rayleigh small-scale fading; if `false`, pure AWGN.
    pub rayleigh_fading: bool,
    /// Reference slot bandwidth in bytes at 10 dB SNR (used for Shannon capacity scaling).
    pub ref_slot_bytes: usize,
}

impl MockFadingOracle {
    pub fn new(base_snr_db: f32, seed: u64, rayleigh_fading: bool) -> Self {
        Self {
            base_snr_db,
            seed,
            rayleigh_fading,
            ref_slot_bytes: 32_768,
        }
    }

    #[inline]
    fn sample_fading_gain_db(&self, session_id: u64, seq_num: u32) -> f32 {
        if !self.rayleigh_fading {
            return 0.0;
        }
        // Deterministic per-PDU key mixing
        let mixed = self
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ session_id.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (seq_num as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mut rng = ChaCha8Rng::seed_from_u64(mixed);

        // Complex Gaussian h = (x + j y) / sqrt(2), so |h|^2 ~ Exp(1)
        // Draw exponential power gain via inverse transform: -ln(U)
        let u: f64 = rng.gen_range(1e-6_f64..1.0_f64);
        let power_gain = -u.ln();
        (10.0 * power_gain.log10()).clamp(-20.0, 10.0) as f32
    }
}

impl ChannelOracle for MockFadingOracle {
    fn query_link(&self, session_id: u64, seq_num: u32) -> ChannelState {
        let fading_gain_db = self.sample_fading_gain_db(session_id, seq_num);
        let snr_db = self.base_snr_db + fading_gain_db;

        // Shannon spectral efficiency scaling: C ~ log2(1 + SNR_lin)
        let snr_lin = 10.0_f32.powf(snr_db / 10.0);
        let ref_se = (1.0_f32 + 10.0_f32).log2(); // log2(1 + 10) at 10 dB
        let cur_se = (1.0_f32 + snr_lin).log2();
        let cap = ((self.ref_slot_bytes as f32) * (cur_se / ref_se)).max(256.0) as usize;

        ChannelState {
            snr_db,
            fading_gain_db,
            slot_capacity_bytes: cap,
        }
    }
}

/// Optional PyO3-backed NVIDIA Sionna channel oracle (`--features sionna-pyo3`).
/// Calls `sionna_bridge.channel_sim.get_channel_snr` in an embedded Python interpreter.
#[cfg(feature = "sionna-pyo3")]
pub struct PyO3SionnaOracle {
    pub base_snr_db: f32,
    pub channel_model: String,
    pub seed: u64,
    pub ref_slot_bytes: usize,
}

#[cfg(feature = "sionna-pyo3")]
impl PyO3SionnaOracle {
    pub fn new(base_snr_db: f32, channel_model: impl Into<String>, seed: u64) -> Self {
        Self {
            base_snr_db,
            channel_model: channel_model.into(),
            seed,
            ref_slot_bytes: 32_768,
        }
    }
}

#[cfg(feature = "sionna-pyo3")]
impl ChannelOracle for PyO3SionnaOracle {
    fn query_link(&self, session_id: u64, seq_num: u32) -> ChannelState {
        use pyo3::prelude::*;

        let snr_db = Python::with_gil(|py| -> PyResult<f32> {
            let module = py.import("sionna_bridge.channel_sim")?;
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
        let snr_lin = 10.0_f32.powf(snr_db / 10.0);
        let ref_se = (1.0_f32 + 10.0_f32).log2();
        let cur_se = (1.0_f32 + snr_lin).log2();
        let cap = ((self.ref_slot_bytes as f32) * (cur_se / ref_se)).max(256.0) as usize;

        ChannelState {
            snr_db,
            fading_gain_db,
            slot_capacity_bytes: cap,
        }
    }
}
