# Superlinear Circuit Lower Bounds: Sharp 2D-Grid Ceilings in `SPACE[O(n)]`/`ATIME[O(n)]` and an Elementary Proof in `P`

**Author:** Gajesh Naik *(with Gemini 4 Neon and GPT-6.3-Astra)*  
**Date:** December 15, 2026

This repository contains two self-contained, zero-external-preprint manuscripts (LaTeX sources and compiled PDFs) together with exact-arithmetic Python verification suites directly addressing **Open Questions 1, 2, and 3** of Ryan Williams's December 13, 2026 preprint *"A Simpler Superlinear Circuit Lower Bound for Linear Space"* (`[Wil26]`).

---

## Summary of Main Results

### Paper 1 — Hitting the 2D-Grid Ceiling in Distributed Diagonalization via Symmetric Free-Fermion Telescoping (Addressing `[Wil26]` Open Questions 1 & 2)

- **Manuscript:** [papers/paper1_space_atime_ceiling.pdf](papers/paper1_space_atime_ceiling.pdf) ([LaTeX](papers/paper1_space_atime_ceiling.tex))
- **Verifiers:** [verification/verify_paper1.py](verification/verify_paper1.py), [verification/verify_beyond_half.py](verification/verify_beyond_half.py)

Building on `[Wil26]`'s distributed clique diagonalization and an inline, sign-free $\mathbb{F}_2$ derivation of the integral free-fermion crossing construction of Kirill Khoruzhii (`[Kho26]`) and OpenAI (`[Ope26b, Theorem 4.1 (Shifted crossing)]`, via Kac–Wang free fermions `[KW94]`), we introduce **Symmetric Free-Fermion Telescoping** together with the explicit block Pascal-involution inverse $C^{-1} = P_{\rm blk}^\top P_{\rm blk} \pmod 2$, global weight-sum Jensen compression, $2q$-th moment conditional-expectation derandomization, balanced binary XOR-trees, and sequential multi-tape binary counters:

| Target (`[Wil26]`, Dec 13, 2026) | `[Wil26]` Bound | **Paper 1 Bound (Theorems 1–9)** |
|---|---|---|
| **`SPACE[O(n)]`** (Thm 1, Thm 3, OQ 1) | $\Omega(n(\log n)^{0.0740})$ (`Thm 3`) | **$\Omega\!\left(n\sqrt{\frac{\log n}{\log\log n}}\right)$** for one explicit language *(Thm 1; tight up to $O(1)$ on 2D grids)* |
| **`ATIME[O(n)]`** (Thm 4, OQ 2 Part 1) | $\Omega(n(\log n)^{1/88})$ (`1/66` via Chebyshev) | **$\Omega\!\left(n\frac{\sqrt{\log n}}{\log\log n}\right)$** for one explicit language *(Thm 2; resolves OQ 2 Part 1)* |
| **Size vs. Cutwidth** (Thm 2) | $\Omega(n^{4/3}/\log n)$ size OR $\Omega(n^{2/3})$ cw (`SPACE` only) | **$\forall R \in [C\log n, \frac{1}{12}\sqrt{n}]$:** $\Omega(Rn/\log n)$ size OR $\Omega(n/R)$ cw in **`SPACE[O(n)] ∩ ATIME[O(n)]`** ($\Omega(n^{3/2}/\log n)$ vs $\Omega(\sqrt{n})$ at $R = \Theta(\sqrt{n})$, Thm 3) |
| **$\oplus\mathrm{TIME}$ vs. circuits** (OQ 2) | — | **$\oplus\mathrm{TIME}_{\rm RATM}[O(n(\log n)^\gamma)] \not\subseteq \mathrm{SIZE}(c_\gamma n(\log n)^\gamma)$** ($\forall \gamma < 1/2$) and **$\oplus\mathrm{TIME}_{\rm RATM}[O(n f(n))] \not\subseteq \mathrm{SIZE}(O(n))$** for every constructible $f(n) = \omega(1)$ (random-access $\oplus\mathrm{TM}$ with $O(\log n)$-time seeks); $\oplus\mathrm{TIME}_{\rm multi}[O(n(\log n)^{\gamma+1})] \not\subseteq \mathrm{SIZE}(c_\gamma n(\log n)^\gamma)$ (Thm 4) |
| **Matching $\gamma = 1/2$ Barriers** (Thm 5, OQ 1 & 2) | $t$-cube $\sqrt{2/(\pi t)}$ (`Thm 5`) | **Hahn–Banach $m$-axis 2D-square ceiling ($\gamma \le 1/2$, Thm 5)**, global Euclidean spectral wall $\sum_{j=1}^t \rho_j^2 \ge 1$ for all $t \ge 2$ (Thm 6), Flanders slice-rank wall on affine-plane hexagons (Thm 7), $\min_{A,B}\operatorname{rank}(\operatorname{SWAP}_N - A\otimes B) = \binom{N}{2}$ over every field (Prop 8.2), `only if` $\operatorname{char}(\mathbb{F}) \mid q$ trace obstruction (Thm 8), and Håstad black-box/oracle alternation bound $k = \Omega(n/\log T)$ (Thm 9) |

---

### Paper 2 — An Elementary, Spectrum-Free Superlinear Boolean Circuit Lower Bound in `P` (Resolving `[Wil26]` Open Question 3)

- **Manuscript:** [papers/paper2_elementary_p_lower_bound.pdf](papers/paper2_elementary_p_lower_bound.pdf) ([LaTeX](papers/paper2_elementary_p_lower_bound.tex))
- **Verifier:** [verification/verify_paper2.py](verification/verify_paper2.py)

First proved via Strassen's asymptotic spectrum of tensors and Euclidean spectral geometry by OpenAI (`[Ope26c]`, `[Ope26b]`), we give a **100% self-contained, elementary proof** — with **zero** Strassen asymptotic spectra, **zero** $\mathrm{CAT}(0)$ geometry, **zero** ports/no-ports dichotomy, and **zero** external preprints — that one fixed uniform total language $L_{\rm joint} \in \mathsf{P}$ (combining a polynomial-clock universal Turing machine evaluator $U$ with pairwise word distinctness $D_w$) satisfies:
$$\exists \sigma_0 > 0,\ \exists N_0\ \forall n \ge N_0:\quad C_{B_2}(L_{{\rm joint}, n}) > n (\log_2 n)^{\sigma_0},$$
and in particular for every two integers $C, R \ge 1$, $C_{B_2}(L_{{\rm joint}, n}) \ge C n (\log_2 \log_2 n)^R$ for all $n \ge N(C, R)$ with zero subtractive remainder. Every analytical and combinatorial tool (four-site $\mathbb{F}_2$ CAR identity, quadratic six-site saving, 16-permutation expander, discrete coarea/Laplacian flow self-refresh, $K = 4d^2$ pairwise packing, and deterministic $\mathsf{P}$-time Valiant-routed distributed diagonalization) is proved inline from scratch.

---

## Reproducing All Verification Checks

Requires Python 3.9+ (`verify_paper2.py` uses only the Python standard library and exact integer/rational arithmetic; `verify_paper1.py` and `verify_beyond_half.py` additionally use `numpy`). Finite scripts verify finite symbolic identities, matrix factorizations, and parameter budgets; all asymptotic claims rest on the complete proofs in the manuscripts.

```bash
python3 verification/run_all.py
```

To rebuild both PDFs from LaTeX source (tested with `tectonic`, zero errors/warnings):

```bash
tectonic papers/paper1_space_atime_ceiling.tex
tectonic papers/paper2_elementary_p_lower_bound.tex
```

---

## Attribution and AI Transparency

Following the transparency norm set in `[Wil26]`, these proofs, parameter schedules, barriers, and verification scripts were developed with AI assistance (**Gemini 4 Neon** and **GPT-6.3-Astra**) under human supervision, subjected to multiple rounds of independent adversarial auditing (including a zero-context cold-start referee check of the compiled PDFs), and checked against standalone Python verification suites. We explicitly credit:
- **Ryan Williams (`[Wil26]`, Dec 13, 2026)** for distributed clique diagonalization and framing Open Questions 1–3;
- **Kirill Khoruzhii (`[Kho26]`, Nov 2/4, 2026)** and **OpenAI (`[Ope26b, Theorem 4.1 (Shifted crossing)]`, `[Ope26c]`, Nov 24, 2026)** for the integral free-fermion crossing construction (building on Kac–Wang `[KW94]`) and the self-replay paradigm;
- **Anthropic (`[Ant26]`, Oct 2026)** and **OpenAI (`[Ope26a]`, Oct 25, 2026)** for grid-based rectangle expansion and Boolean tensor-network encodings.

## License

MIT License — see [LICENSE](LICENSE).
