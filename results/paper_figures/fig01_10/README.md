# Paper Figures Index (Figures 1–10)

This directory organizes Figures 1–10 of `HSTU_Streaming.pdf` in the same layout as `../eval/` (`fig11`–`fig16`), using symlinks back to the original script/data locations in `../background_motivation/` and `../dense-method/` so existing training/slurm scripts continue to work unchanged.

| Paper Figure | Folder | Main Outputs | Script | Notes |
|---|---|---|---|---|
| **Fig. 1** | *(external diagram)* | — | — | HSTU Model Structure (drawn externally) |
| **Fig. 2** | *(external diagram)* | — | — | GR Online Inference System Architecture (drawn externally) |
| **Fig. 3** | [fig03_update_strategy](./fig03_update_strategy/) | `hero.png` / `.pdf` | `plot.py` | Three-dataset update strategy NDCG@10 |
| **Fig. 4a** | [fig04a_emb_kv_cost](./fig04a_emb_kv_cost/) | `figure.png` / `.pdf` | `plot.py` | Embedding-KV refresh latency vs. sequence length |
| **Fig. 4b** | [fig04b_dense_kv_spike](./fig04b_dense_kv_spike/) | `figure.png` / `.pdf` | `plot.py` | Periodic dense update latency spikes |
| **Fig. 5** | [fig05_delta_quality](./fig05_delta_quality/) | `figure.png` / `.pdf` | `plot.py` | Item-delta angle & ranking fidelity |
| **Fig. 6** | *(external diagram)* | — | — | Overall Serving Pipeline of GRUpdate (drawn externally) |
| **Fig. 7** | *(external diagram)* | — | — | Architecture of AngularAdapter (drawn externally) |
| **Fig. 8** | [fig08_adapter_motivation](./fig08_adapter_motivation/) | `figure_a.png`, `figure_b.png` | `plot.py` | Position-dependent angle & top-K drift recovery |
| **Fig. 9** | *(external diagram)* | — | — | Mean compensation vs. AngularAdapter (drawn externally) |
| **Fig. 10a** | [fig10a_cpu_idle](./fig10a_cpu_idle/) | `figure.png` / `.pdf` | `plot.py` | Host CPU utilization at peak-hour SLO |
| **Fig. 10b** | [fig10b_l3_isolation](./fig10b_l3_isolation/) | `fig_l3_trace.png` / `.pdf` | `plot_l3_trace.py` | Serving latency w/ vs. w/o LLC isolation |
| **Fig. 10c** | [fig10c_user_skew](./fig10c_user_skew/) | `fig_user_value.png` / `.pdf` | `plot.py` | Per-user request skew across datasets |

For **Figures 11–16**, see `../eval/` (and `scripts/plotting/`).
