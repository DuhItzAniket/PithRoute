use std::time::Instant;

use pare_upf::{
    prune_and_pack, reconstruct_tensor, ChannelContext, MagnitudePruner, PruningPolicy,
    SensitivityPruner, SnrAdaptivePruner, TensorView,
};
use pith_protocol::{BitmaskView, WireDType};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn parse_dtype(dtype: &str) -> PyResult<WireDType> {
    match dtype.to_lowercase().as_str() {
        "f32" | "fp32" | "float32" => Ok(WireDType::F32),
        "f16" | "fp16" | "float16" => Ok(WireDType::F16),
        "bf16" | "bfloat16" => Ok(WireDType::BF16),
        "i8" | "int8" => Ok(WireDType::I8),
        other => Err(PyValueError::new_err(format!("unsupported dtype: {other}"))),
    }
}

/// Prune and pack a raw little-endian NCHW tensor buffer using native Rust `PareUPF`.
///
/// Returns `(mask_bytes, sparse_payload_bytes, pruning_ratio, retained_channels, proc_us)`.
#[pyfunction]
#[pyo3(signature = (
    data,
    shape,
    dtype = "f16",
    policy = "snr-adaptive",
    snr_db = 8.0,
    fixed_ratio = 0.5,
    target_budget_bytes = None,
    accuracy_floor = 0.85,
    sensitivity_weights = None
))]
#[allow(clippy::too_many_arguments)]
fn pare_prune_and_pack<'py>(
    py: Python<'py>,
    data: &[u8],
    shape: [usize; 4],
    dtype: &str,
    policy: &str,
    snr_db: f32,
    fixed_ratio: f32,
    target_budget_bytes: Option<usize>,
    accuracy_floor: f32,
    sensitivity_weights: Option<Vec<f32>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, f32, usize, f64)> {
    let wire_dtype = parse_dtype(dtype)?;
    let view = TensorView::new(data, shape, wire_dtype)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let ctx = ChannelContext {
        snr_db,
        target_bit_budget_bytes: target_budget_bytes,
        accuracy_floor,
        deadline_us: 500,
        sensitivity_weights: sensitivity_weights.as_deref(),
    };

    let mag = MagnitudePruner::new(fixed_ratio);
    let snr = SnrAdaptivePruner::default();
    let sens = SensitivityPruner::default();

    let policy_ref: &dyn PruningPolicy = match policy.to_lowercase().as_str() {
        "magnitude" | "static" => &mag,
        "sensitivity" => &sens,
        "snr-adaptive" | "joint-pareto" | "adaptive" => &snr,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown policy '{other}' (expected magnitude, snr-adaptive, sensitivity, or joint-pareto)"
            )))
        }
    };

    let mut mask = Vec::with_capacity(shape[1].div_ceil(8));
    let mut packed = Vec::with_capacity(data.len());

    let t0 = Instant::now();
    let dec = prune_and_pack(policy_ref, &view, &ctx, &mut mask, &mut packed)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let proc_us = t0.elapsed().as_nanos() as f64 / 1000.0;

    Ok((
        PyBytes::new(py, &mask),
        PyBytes::new(py, &packed),
        dec.pruning_ratio,
        dec.retained_channels,
        proc_us,
    ))
}

/// Reconstruct a dense NCHW tensor buffer at the egress edge by zero-filling pruned channels.
///
/// Returns `(dense_bytes, proc_us)`.
#[pyfunction]
#[pyo3(signature = (sparse_payload, mask_bytes, shape, dtype = "f16"))]
fn pare_reconstruct<'py>(
    py: Python<'py>,
    sparse_payload: &[u8],
    mask_bytes: &[u8],
    shape: [usize; 4],
    dtype: &str,
) -> PyResult<(Bound<'py, PyBytes>, f64)> {
    let wire_dtype = parse_dtype(dtype)?;
    let mask_view = BitmaskView::new(mask_bytes, shape[1]);
    let dense_len = shape[0] * shape[1] * shape[2] * shape[3] * wire_dtype.elem_size();
    let mut dense = Vec::with_capacity(dense_len);

    let t0 = Instant::now();
    reconstruct_tensor(sparse_payload, shape, wire_dtype, mask_view, &mut dense)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let proc_us = t0.elapsed().as_nanos() as f64 / 1000.0;

    Ok((PyBytes::new(py, &dense), proc_us))
}

#[pymodule]
fn pare_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pare_prune_and_pack, m)?)?;
    m.add_function(wrap_pyfunction!(pare_reconstruct, m)?)?;
    Ok(())
}
