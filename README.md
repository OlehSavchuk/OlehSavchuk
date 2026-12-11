### Oleh Savchuk, PhD — Quantitative Research · Probabilistic ML · GPU / C++ Systems

Building exact-likelihood generative models, differentiable numerical solvers, and high-throughput GPU/C++ systems for noisy, high-variance data.

🌐 **[olehsavchuk.github.io](https://olehsavchuk.github.io)** · 📄 **[1-Page Quant/ML Resume](https://olehsavchuk.github.io/uploads/Oleh_Savchuk_Resume.pdf)** · 💼 **[LinkedIn](https://www.linkedin.com/in/oleh-savchuk-5640291b9/)** · 🎓 **[Google Scholar](https://scholar.google.com/citations?user=pEXcS4EAAAAJ)** · ✉️ **savchukolegv@gmail.com**

---

#### Selected Systems & Research

| Project | Stack | Highlight |
| :--- | :--- | :--- |
| [**`rg-fftflow`**](https://github.com/OlehSavchuk/rg-fftflow) | PyTorch · Quant Finance | Wilsonian IR–UV spectral normalizing flows (`log\|det J\| = 0`) for intraday volatility (`#1` Peak CRPS `0.286`, `0.94%` ECE) & 10-asset walk-forward execution (`+1.32` OOS Sharpe, `-8.51%` MaxDD vs. `-73.94%` B&H, `4.44%` CPCV PBO) |
| [**`spectralhydro`**](https://github.com/OlehSavchuk/spectralhydro) | JAX · cuFFT · Autodiff | 3+1D pseudo-spectral linearized relativistic hydrodynamics & backward discrete adjoints (`5.4 s` on 1 GPU — `780×–8.9×10⁵×` faster than FEM/MC; `2.23×10⁻¹⁵` stochastic conservation) |
| [**`cuda-cluster-transport`**](https://github.com/OlehSavchuk/cuda-cluster-transport) | CUDA C++17 · OpenMP | Batched shared-memory GPU QMD & Boltzmann transport achieving `179×–486×` CPU speedups across 500k-event simulation campaigns |
| [**`FFTFlow`**](https://github.com/OlehSavchuk/FFTFlow) | TensorFlow Probability | Fourier-domain spectral normalizing flows for lattice field theory (*Phys. Rev. D* **107**, 056001) |
| [**`ML-for-Femtoscopy`**](https://github.com/OlehSavchuk/ML-for-Femtoscopy) | PyTorch · TF Probability | Differentiable normalizing-flow inverse solver recovering 3D latent density distributions from noisy correlation measurements |
| [**`JAX-accelerated-Bayesian`**](https://github.com/OlehSavchuk/JAX-accelerated-Bayesian) | JAX · Bayesian Inference | Accelerated Bayesian parameter inference & surrogate modeling for experimental momentum correlations |

---

**Core Stack:** `Python` · `C++17` · `CUDA` · `PyTorch` · `JAX` · `Pybind11` · `OpenMP/MPI` · `Normalizing Flows` · `Bayesian Inference` · `Time-Series & Risk Modeling`
