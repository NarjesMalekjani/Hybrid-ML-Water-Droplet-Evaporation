# Water Droplet Evaporation | Hybrid ML

**Scientific Machine Learning · Heat & Mass Transfer · Keras**

[![Open the live interactive dashboard](water_demo_results/open_dashboard.svg)](https://narjesmalekjani.github.io/Hybrid-ML-Water-Droplet-Evaporation/)

**[Launch the live demo](https://narjesmalekjani.github.io/Hybrid-ML-Water-Droplet-Evaporation/)** — explore the models directly in your browser. No download or Python needed.

Can a neural network generalize better when it learns a correction to a physical model, rather than the entire process from scratch?

This independent educational example compares four predictors of pure-water droplet evaporation lifetime against a quasi-steady numerical reference. All three networks train from scratch, with no external datasets or weights.

## Try it

- **[Online interactive dashboard](https://narjesmalekjani.github.io/Hybrid-ML-Water-Droplet-Evaporation/)** — change temperature, diameter, air velocity and humidity, and inspect the model errors directly in your browser.

- **[Water_Droplet_Hybrid_ML.ipynb](Water_Droplet_Hybrid_ML.ipynb)** — open in Google Colab, select **Run all**, then change the four operating conditions in Section 5 and rerun that cell without retraining. For the optional offline dashboard export, also upload [`dashboard_template.html`](dashboard_template.html) beside the notebook in Colab's working directory, or clone the full repository first.
- **[Offline dashboard](water_demo_results/interactive_dashboard.html)** — download the HTML file and open it in your browser. Compare the held-out benchmark, then inspect separate data-driven and Hybrid ANN error panels across training and extrapolation temperatures. The controls select from 720 precomputed operating conditions. No Python or internet is needed for this snapshot.

> Colab link after public release: [Open in Colab](https://colab.research.google.com/github/NarjesMalekjani/Hybrid-ML-Water-Droplet-Evaporation/blob/main/Water_Droplet_Hybrid_ML.ipynb) (requires the repository to have this exact name and be accessible).

## What the models learn

| Method | Inputs / physics | Prediction |
|---|---|---|
| Frozen physics | Initial heat/mass-transfer balance; constant initial evaporation coefficient | Analytical lifetime |
| Data-driven ANN | Temperature, humidity ratio, diameter, velocity | Log lifetime |
| Dimensionless ANN | Initial Re, Sc, Pr, Spalding number, density ratio | Log Fourier number |
| Hybrid ANN | Same raw inputs as the data-driven ANN; frozen-physics branch | Log correction to physical lifetime |
| Numerical reference | Recomputed surface balance and transfer coefficients as diameter decreases | Synthetic lifetime target |

The hybrid prediction is `t_hybrid = t_frozen × exp(delta_NN)`. Unlike the frozen model, the reference accounts for the variation of Sherwood and Nusselt numbers during shrinkage. Thus there is a genuine (synthetic) discrepancy to learn. This is supervised residual learning, not a PDE PINN.

## Generalization benchmark

Training and validation: 35–90 °C. Held-out interpolation: 35–90 °C. Extrapolation: 95–145 °C. The temperature ranges do not overlap between training and extrapolation. Diameter: 80–800 µm; air velocity: 0.15–2.5 m/s; humidity ratio: 4–18 g/kg dry air. Scaling uses training data only.

| Method | Interpolation MAPE | Extrapolation MAPE |
|---|---:|---:|
| Frozen physics | 11.16% | 10.89% |
| Data-driven ANN | 2.32% | 10.74% |
| Dimensionless ANN | 0.42% | 5.93% |
| Hybrid ANN | 0.07% | 0.22% |

These are the actual values in [`example_metrics.csv`](water_demo_results/example_metrics.csv), rounded to two decimal places. They come from one run with seed 42, Keras 3 and the PyTorch backend on CPU, using **400 independent held-out samples per test range**. The extrapolation MAPE is 10.736079% for the data-driven ANN and 0.216032% for the Hybrid ANN, approximately 49.7 times lower for Hybrid in this run. The notebook uses TensorFlow when available; results may vary on retraining.

## Reading the two chart types

**1. Aggregate held-out MAPE.** The benchmark chart compares all four methods on the two 400-sample test sets. For each sample, `APE (%) = 100 × |predicted lifetime − numerical reference lifetime| / numerical reference lifetime`; MAPE is the mean of those absolute percentage errors. The chart uses the CSV values above. These fixed benchmark results do not change when dashboard controls change.

**2. Absolute-percentage-error temperature panels.** Separate panels show **Data-driven ANN** and **Hybrid ANN**, with explicitly separated **training temperature range (35–90 °C)** and **extrapolation (95–145 °C)** sections. Both models use the same zero-based percentage-error scale so the error magnitudes can be compared directly. Diameter, air velocity and humidity select a slice of the precomputed grid; focus temperature highlights the selected case. Each point is an APE relative to the synthetic numerical reference at that operating condition. Lines only connect the stored discrete temperatures; they do not represent additional model evaluations. The gap between 90 and 95 °C is not evaluated.

The default case is **120 °C, 450 µm, 1.5 m/s and 10 g/kg dry air**. Points within 35–90 °C are evaluations in the training *temperature range*, not errors measured on the training dataset. The temperature panels illustrate a selected slice and are not the 400-sample MAPE benchmark.

Static exports are also included: [held-out MAPE comparison](water_demo_results/model_comparison.png) and [default error panels](water_demo_results/error_sweep.png).

## Data provenance

The notebook generates all labels with its quasi-steady numerical evaporation model; no experimental dataset, published result table, external pretrained weights or remote inference service is used. It draws 1,000 training cases, 250 validation cases and two separate 400-case held-out test sets using seed 42. Temperature, humidity ratio and air velocity are sampled uniformly within their stated ranges; diameter is sampled log-uniformly. The scalers fit only the training cases. The CSV stores the held-out summary statistics from that run, not the underlying 800 test predictions.

The offline dashboard contains a **separate 720-case Cartesian grid**, evaluated using the trained models from the same run:

| Input | Stored values |
|---|---|
| Temperature (°C) | 35, 50, 70, 90, 95, 110, 120, 130, 145 |
| Initial diameter (µm) | 80, 200, 450, 600, 800 |
| Air velocity (m/s) | 0.15, 0.5, 1.5, 2.5 |
| Humidity ratio (g/kg dry air) | 4, 10, 14, 18 |

The HTML stores the numerical reference, frozen-physics prediction and three ANN lifetime predictions at each grid point, rounded to seven decimal places. Its interactive APE values are calculated from those stored lifetimes. Grid-derived errors and their averages must not be substituted for the independent held-out metrics in `example_metrics.csv`.

## Watch the droplet shrink

▶ **Click the play icon on the GIF, or open the full-size animation below.**

![Evaporating water droplet](water_demo_results/droplet_evaporation.gif)

[Open the full-size animation](water_demo_results/droplet_evaporation.gif)

The animation shows two physical diameter trajectories. The neural networks predict lifetime only; they do not solve the time-dependent diameter trajectory.

## Run locally

Download or clone the full repository, install `requirements.txt` in a Python environment, then open the notebook in Jupyter. Keep `dashboard_template.html` beside the notebook: its optional dashboard-export cell reads this shared template. TensorFlow is the default backend; Keras 3 with PyTorch also works when TensorFlow is unavailable. The notebook regenerates the numerical results, charts and interactive offline dashboard in `water_demo_results/`. A retrained run can produce different metrics; keep its CSV, aggregate chart and reported README values together. The separate dashboard_preview.png file is a saved snapshot and is not regenerated by the notebook or used as an additional validation dataset.

## Demo scope

Independent educational implementation inspired by the cited research, not a reproduction of their published numerical results. The reference is a simplified quasi-steady model with approximate film properties, constant liquid density and fixed relative gas velocity. Heat-side blowing corrections, transient warm-up, radiation, solutes and experimental validation are outside the scope. No claim is made that the hybrid model is faster or more accurate than the numerical model that generates the synthetic labels.

## Scientific background

- Malekjani, N., Kharaghani, A. & Tsotsas, E. (2025). *Chemical Engineering Science*, 306, 121214. [DOI](https://doi.org/10.1016/j.ces.2025.121214)
- Malekjani, N., Kharaghani, A. & Tsotsas, E. (2025). *Chemical Engineering Science*, 316, 121911. [DOI](https://doi.org/10.1016/j.ces.2025.121911)
- Malekjani, N., Kharaghani, A. & Tsotsas, E. (2026). *Chemical Engineering Research and Design*, 228, 469–483. [DOI](https://doi.org/10.1016/j.cherd.2026.03.016)
- Water saturation pressure: [IAPWS/Wagner–Pruss correlation](https://www.eol.ucar.edu/data-software/conventions-and-standards/water-vapor-pressure-formulations).
- Ranz and Marshall (1952), *Evaporation from drops*, Chemical Engineering Progress 48.
