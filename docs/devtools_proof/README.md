# NVIDIA DevTools & Program Verification Proofs

This directory holds reproducible **NVIDIA DevTools execution proofs** and program verification artifacts captured on **NVIDIA A100-SXM4-40GB** (`2026-12-17T20:28:27Z`) for research contrast and engineering auditability.

<p align="center">
  <img src="nvidia_devtools_proof.png" alt="NVIDIA DevTools Execution Proof — A100-SXM4-40GB, CUDA 13.0, Sionna 2.2.1, Nsight Systems 2025.3.1.0" width="96%"/>
</p>

## Committed Proof Artifacts

| Proof Artifact | Status | Verified Contents |
| :--- | :---: | :--- |
| [`nvidia_devtools_proof.png`](nvidia_devtools_proof.png) & [`nvidia_devtools_inventory.txt`](nvidia_devtools_inventory.txt) | **Verified (A100)** | Timestamped (`2026-12-17T20:28:27Z`) `nvidia-smi` (`Driver 580.82.07`, `CUDA 13.0`, active GPU PID 2533 using `1,594 MiB`), `PyTorch 2.14.1+cu130`, **NVIDIA Sionna `2.2.1` (`sionna.phy.ofdm=True`)**, `NVCC 13.0.88`, and **NVIDIA Nsight Systems `2025.3.1.0`**. |
| [`nsys_profile_stats.txt`](nsys_profile_stats.txt) | **Verified (A100)** | Full 8-section `nsys profile --stats=true` report for live Sionna 2.2.1 **3GPP TR 38.901 TDL-C OFDM + LS/LMMSE + 5G NR LDPC** (16-QAM MCS 12, `0.0` BER): **5,503 `cudaLaunchKernel` calls** (median `6.96 µs`), **107 `cudaMemcpyAsync` transfers** (`3.663 MB` D2D / `1.341 MB` H2D / `0.546 MB` D2H), and real Ampere complex kernels (`ampere_cgemm_64x32_nt`, `potrf_cta_lower_batch<float2>`, `trsm_batch_right_upper/lower`, `reduction_prod_kernel`, CUB `DeviceSelect::Flagged` & `DeviceReduce::Sum`). |
| `nvidia_6g_developer_account.png` *(optional local upload)* | *User-local* | Optional redacted screenshot captured locally from your authenticated NVIDIA Developer Portal (`developer.nvidia.com`) confirming NVIDIA 6G Developer Program enrollment. *(Keep personal credentials/tokens redacted before committing.)* |

