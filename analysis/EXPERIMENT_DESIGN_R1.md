# Experiment design, journal round 1

Written 2026-12-22, before any run of the design below.

**Already seen.** All results of the submitted version, and one exploratory probe
(`analysis/exploratory_dead_time_probe.py`: Castilla y León, dead time
0/10/20/50 ns, afterpulsing 0/5 %). The probe showed that dead time lowers the
connectivity and can put e_d ahead of eta_det on S_LCC. That is therefore not
a blind prediction. The ranges below come from the literature, not from the probe.

## 1. Link model

Submitted model plus, per receiver of two detectors sharing the clicks equally:
- afterpulsing: extra clicks p_ap*Q with error 1/2, on the total and single-photon terms;
- non-paralysable dead time: R = R0 / (1 + f_rep*Q'*tau/2), Q' = Q(1+p_ap).
With tau = p_ap = 0 it must equal the submitted model exactly.
Not modelled: recursive afterpulsing, dependence of p_ap on tau, efficiency loss at high rate.

## 2. Inputs (10, mutually independent)

Detector quantities are dependent through the technology. They are generated from an
independent technology switch and independent within-technology quantiles
(Rosenblatt construction), so Sobol indices remain defined.

| Input | Distribution |
|---|---|
| T, technology | InGaAs/InP or SNSPD, probability 1/2 each |
| u_eta, u_dc, u_tau, u_ap | U(0,1), mapped below |
| alpha, e_d, mu, f_EC, L0 | as submitted; e_d no longer tied to the detector |

| Quantity | InGaAs/InP | SNSPD |
|---|---|---|
| eta_det, uniform | 0.20-0.60 | 0.60-0.85 |
| p_dc per gate, log-uniform | 1.3e-6 - 2.25e-4 at eta <= 0.31; 2.7e-4 - 4.7e-4 at eta >= 0.55 | 1e-8 - 1e-7 |
| tau (ns), log-uniform | 1.5 - 200 | 0.7 - 50 |
| p_ap, uniform | 0.014 - 0.044 at eta <= 0.31; 0.048 - 0.148 at eta >= 0.55 | 0 |

InGaAs/InP bounds are interpolated between the two efficiencies. They envelop the
devices gated at 1 GHz or more and characterised at 1550 nm in Table 1 of the review
arXiv:2408.06921 (p_dc = dark count rate / gate frequency), plus Yuan 2018:

| eta | p_dc | tau (ns) | p_ap | Ref. in the review |
|---|---|---|---|---|
| 0.30 | 2.2e-5 | 1.5 | 1.5 % | 68 |
| 0.55 | 3.0e-4 | 10 | 10.2 % | 67 (Comandar 2015) |
| 0.21 | 8.0e-5 | 80 | 1.4 % | 88 |
| 0.204 | 2.2e-5 | 160 | 3.5 % | 69 |
| 0.559 | 4.7e-4 | 200 | 4.8 % | 111 |
| 0.60 | 2.7e-4 | 88 | 14.8 % | 23 (Fang 2020) |
| 0.21 | 1.5e-6 | 20 | 1.4 % | 55 |
| 0.30 | 1.3e-6 | 2 | 2.3 % | 80 |
| 0.31 | 2.25e-4 | not stated | 4.4 % | Yuan 2018, 450 kHz over two detectors |

SNSPD: 0.7 ns (8 pixels), 50 ns (typical single pixel), 78 % total efficiency and
31-52 dark counts/s, Li 2023. The submitted InGaAs/InP range (p_dc up to 1e-5,
eta from 0.10) did not contain most gigahertz-gated devices.

Checked against the full texts on 2026-12-22, before any run. The first draft had
narrower InGaAs/InP bounds taken from search extracts. Eta here is device efficiency for
InGaAs/InP; receiver optical loss (about 2 dB in Yuan 2018) is not added, which favours it.

## 3. Topologies

Castilla y León and mainland Spain as submitted, plus three published networks that share
no node with them or each other: SANET (46 nodes, 55 links, median 32 km), IRIS
(50, 64, 42 km), Germany50 (50, 88, 95 km). Great-circle lengths; factor 1.3 as control.
All nodes are assumed trusted relays; no relay is inserted in long links.

## 4. Thresholds

No threshold is chosen from output variance. Indices are reported as curves over
R_min = 1, 2, 5 x 10^k, k = 3..6, and 1e7, 2e7, 3e7 bit/s. Tables use 1e5, 1e6, 5e6, 2e7.
Constant outputs are reported as constant.

## 5. Analyses

| Id | Analysis | N |
|---|---|---|
| P | Principal, all five topologies | 4096 |
| G | Within each technology (9 inputs) | 4096 |
| H | Per-link heterogeneity in alpha, e_d, L0: network value + normal deviation, sd = 10 % and 25 % of the range, reflected at the bounds; deviates fixed by seed. Five fields; mainland Spain 25 % and one field only | 1024 |
| E | Existence of a usable link (Sobol) and bottleneck capacity given existence. Conditioning makes inputs dependent: Shapley effects there, Sobol only where no sample is empty | 4096 |
| L | L0 in 0.5-2 dB and 2-6 dB | 1024 |
| D | Triangular priors; p_dc uniform instead of log-uniform | 1024 |
| S | Interaction-free surrogate, as submitted | 4096 |
| F | Finite-key penalty (Lim 2014) on 10, 28 and 45 km links, blocks 1e7-1e10 | - |
| B | Submitted model on the new inputs, tau = p_ap = 0, to isolate the detector effect | 4096 |

## 6. Decision rules

- Ranking resolved: half-width of the leading S_T at most 25 % of it (unchanged).
- Two inputs are tied if their 95 % intervals overlap.
- A ranking is "robust to X" only if the first two inputs keep their order, or tie, under X.
- Every analysis above is reported whatever its result. Deviations are logged here, dated.

## 7. Log of additions and deviations

2026-12-22, before any run of this design:
- S is also run within each technology. T and u_eta combine into eta, so in the mixed
  design the surrogate is not additive in the inputs even in logarithms.
- X (new): Shapley effects of the nine physical inputs (eta_det, p_dc, tau, p_ap and the
  five others) under their joint distribution, without the technology switch as an input.
  All 2^9 subsets, 4096 outer draws, exact conditional resampling.
- E uses the same estimator: all subsets, conditional redraw by rejection.
- R (named in section 3, missing in section 5): route factor 1.3, N = 1024.
- M (new): conditional map of S_LCC over eta_det and tau, other inputs at their centre.
- Global efficiency in mainland Spain is tabulated every 20 links and interpolated
  (maximum relative error found 4.6e-4).
- R16 (new): route factor 1.6, N = 1024. Measured route/geodesic ratios of 1.39-2.37 were
  found (Foletto et al., arXiv:2611.12279) after 1.3 had been fixed. Added while the batch
  was running and before any index of this design had been read.
- E is not computed when fewer than 5 % of the draws leave a usable link: the conditional
  redraw is then impractically slow (Germany50, 2e7 bit/s). Decided on run time, without a result.
- Indices of an output that is almost constant are numerically meaningless (very large values
  or zero half-width). They fail the 25 % rule or have a leading S_T outside (0, 1.5), and are
  reported as unresolved. The second condition was added after seeing such values.
- H in mainland Spain: usable-link, largest-component and isolated-node fractions and the
  median rate only; global efficiency, reach, pairs and bottleneck are not computed (run time).
- C (new): seed replicates (five designs, N = 4096) and base sizes 1024-8192 for S_LCC and the
  median rate, all topologies but mainland Spain. Mainland Spain heterogeneity also within each technology.
- 2026-12-22, after the runs: the interpolation error of global efficiency in mainland Spain was
  measured over the whole range of k. It is at most 0.24 % of the maximum, but up to 13 % of the
  value itself when almost no link is usable. An earlier test on six random cases had missed this.
  No table or figure uses that output; it only enters the counts of surrogate comparisons.
