# Global sensitivity analysis of geographically embedded candidate QKD networks

Analysis code and result files for the article *From Optoelectronic Parameters
to Network-Level Performance: A Global Sensitivity Analysis of Geographically
Embedded Candidate Quantum Key Distribution Networks* (Iván García-Cobo,
University of Salamanca; submitted to *Optoelectronics*, MDPI).

The code propagates uncertainty in ten optoelectronic and protocol inputs
through an asymptotic decoy-state BB84 link model, with detector dead time and
afterpulsing, to network-level outputs. It decomposes the output variance with
first- and total-order Sobol indices, and with Shapley effects where the inputs
are dependent. Two detector technologies are covered: InGaAs/InP and
superconducting-nanowire (SNSPD) receivers.

Five topologies are used: candidate links of at most 45 km over the real
locations of 267 municipalities in Castilla y León and 3102 in mainland Spain,
and three published networks (SANET, IRIS, Germany50). All links are estimates
from great-circle distances. No deployed QKD network is modelled.

Version 2.0.0 replaces the analysis of v1.0.0. What changed is listed in
[Changes from v1.0.0](#changes-from-v100).

## Layout

| Path | Contents |
|---|---|
| `analysis/*_r1.py` | Current analysis (version 2) |
| `analysis/EXPERIMENT_DESIGN_R1.md` | Its design, written before the runs, with a dated log of additions and deviations |
| `analysis/`, other scripts | First version. Some are still used: `config.py`, `link_model.py`, `network_metrics.py`, `prefix_metrics.py`, `topology.py`, `figstyle.py` |
| `analysis/EXPERIMENT_DESIGN.md`, `analysis/PARAMETER_RANGES.md` | Design and input ranges of the first version |
| `data/` | The three published topologies, and `fetch_data.py`, which rebuilds the municipality files (see `data/README.md`) |
| `results/r1/` | Result files of the current version |
| `figures/` | Empty; filled by the scripts |

## Setup

Python 3.12 or later. Run everything from the repository root.

```
python3 -m venv .venv
./.venv/bin/python -m pip install -r analysis/requirements.txt
./.venv/bin/python data/fetch_data.py      # downloads and checks the upstream listing
```

## Checking the stored results

These need no simulation.

```
PY=.venv/bin/python
$PY analysis/test_link_model_r1.py     # link model, detector mapping, topologies
$PY analysis/test_engine_r1.py         # vectorised engine vs reference; estimators vs SALib (several minutes)
$PY analysis/test_shapley_r1.py
$PY analysis/verify_r1.py              # recomputes the figures quoted in the article
$PY analysis/tables_r1.py              # prints the result tables (LaTeX)
$PY analysis/make_figures_r1.py        # the eight figures as vector PDF
```

`verify_r1.py` exits with status 1 if a claim fails. Its list of claims is
written by hand: a statement that is not in the list is not checked.

## Rerunning the simulation

`<topology>` is one of `cyl`, `spain`, `sanet`, `iris`, `germany50`.
**These scripts write to `results/r1/` and overwrite the stored files**, except
`heterogeneity_r1.py`, which skips a case whose file already exists.

```
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
$PY analysis/run_r1.py <topology> [ids...]     # all analyses, or only those named
$PY analysis/replicates_r1.py <topology>       # not run for spain
$PY analysis/effects_r1.py <topology>
$PY analysis/heterogeneity_r1.py <topology> <sd> <field> <workers> [ingaas|snspd]
$PY analysis/finite_key_r1.py
$PY analysis/map_r1.py
```

In `heterogeneity_r1.py`, `<sd>` is 0.10 or 0.25 and `<field>` is 0 to 4. For
`spain` only 0.25 with field 0 was run, also within each technology.

File names in `results/r1/` are `<id>_<topology>.json`. The ids are those of
`EXPERIMENT_DESIGN_R1.md`; a final `i` or `s` means within InGaAs/InP or within
SNSPD. `A` is the output of `effects_r1.py`. All random numbers are seeded from `analysis/config.py` (`SEED`).

## Changes from v1.0.0

- Dead time and afterpulsing are part of the link model.
- Ten inputs instead of seven: detector technology is an explicit input, and
  detector quantities are sampled within it.
- Three published topologies added.
- Results are given as curves over the required rate instead of at three
  thresholds.
- New analyses: per-link heterogeneity, Shapley effects, finite-key penalty,
  route factors, alternative priors and seed replicates.
- Result files are included.

To reproduce the first version, use the tag `v1.0.0` and its README. Its
scripts remain here, but `make_figures.py` would overwrite
`figure1_pipeline.pdf` and `figure2_topologies.pdf`.

## Licence

Code and result files: MIT (see `LICENSE`). The Topology Bench files in `data/`
are CC BY 4.0 (see `data/README.md`). The municipality coordinates are not
covered and are not included.

## Citation

All versions: doi:10.5281/zenodo.24325732, which resolves to the latest one.
Version 1.0.0: doi:10.5281/zenodo.24325733. See also `CITATION.cff`.
