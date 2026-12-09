# Theory

GlueBind computes the **standard-state binding free energy**, $\Delta G^\circ_{bind}$,
of a binary protein complex or a molecular glue-induced ternary complex. It does so with the
*geometric route*: a path-based thermodynamic cycle in which the two partners are
pulled apart along a physical coordinate under a set of geometric restraints,
with the free-energy cost of every restraint accounted for.

This page explains the method and maps each term onto what GlueBind writes to
disk. For the architecture that implements it, see `GLUEBIND_DESIGN.md`.

## Why a path-based method

Molecular glues are small molecules that induce binding between two proteins
that have little intrinsic affinity for one another. Complex formation is
thought to proceed either by strengthening a weak, pre-existing protein-protein
interaction, or by a conformational rearrangement on glue binding to one partner
that creates a favourable interface for the other. In targeted protein
degradation this induced proximity between a target protein and an E3 ubiquitin
ligase is what drives ubiquitin tagging and subsequent proteasomal degradation.

Because glue-induced complex formation is frequently cooperative, screening
candidates by their individual binary affinity for each protein is unreliable:
the interface is stabilised by protein-protein contacts *and* by the glue's
interactions with both partners at once. The quantity that actually ranks
candidate complexes is the ternary binding free energy.

Several classes of method can estimate it, with a steep accuracy/cost trade-off:

| Method | What it gives | Limitation |
| --- | --- | --- |
| Protein-protein docking | Fast generation and filtering of candidate poses | Empirical scoring; approximate entropy, solvation and dynamics, so it rarely singles out the stable interface |
| MM/GBSA, MM/PBSA | A more physical treatment of the interaction energy | Implicit solvent, limited dynamics, entropy usually neglected |
| Alchemical free energy | Rigorous $\Delta G$ for small ligands | Decoupling a whole protein converges poorly: the desolvation free energy of a large solute is prohibitive |
| **Geometric route (this method)** | Rigorous $\Delta G^\circ_{bind}$ in explicit solvent | Expensive; needs careful restraint and window design |

Alchemical calculations are the standard choice for small-molecule inhibitors,
but they scale badly to protein-protein and ternary complexes, where the system
is large and the desolvation step converges slowly. Path-based methods avoid the
problem entirely by never making the solute disappear - the partners are
separated along a *physical* pathway controlled by a handful of collective
variables (CVs), and a free-energy contribution is computed for each restraint
applied or released along the way.

GlueBind also ships an MM/GBSA implementation
([`gluebind.analysis.mmgbsa`][]) for cheap triage, but the geometric route is
the method the package exists for.

## The geometric route

The first rigorous path-based formalism was established by Woo and Roux
(2005)[^woo], who restrained the relative position and orientation of two
proteins with a set of Euler and polar angles, plus a harmonic restraint on the
protein RMSD to hold each partner's conformation near the bound state. These
degrees of freedom (DoFs) become the CVs that steer unbinding.

GlueBind follows the adaptation of Notari *et al.* (2025)[^notari], which
replaces the Euler and polar angles with **Boresch-style orientational
restraints**[^boresch]. Boresch restraints are already standard in alchemical
binding free energy workflows, are straightforward to implement in OpenMM, and -
decisively - their release free energy in the unbound state has a closed-form
analytical solution, removing one entire umbrella-sampling stage from the cycle.

!!! note "Terminology"
    The literature usually calls the two partners the *receptor* and the
    *ligand* protein. GlueBind calls them the **receptor** and the **target**
    throughout its configuration, code and output, reserving "ligand" for the
    glue where external tools demand it.

### Boresch restraints

Six anchor points are selected - $a$, $b$, $c$ in the glue-bound receptor and
$A$, $B$, $C$ in the target. Harmonic biases are applied to the two angles
$\theta_A$, $\theta_B$ and the three dihedrals $\phi_A$, $\phi_B$, $\phi_C$
formed by those anchors. Each restraint minimum is placed at a stable value
representing the bound-state interface.

The "bonded" anchor pair $a$-$A$ is chosen as the interface centres of mass of
the glue-bound receptor and the target. The radial separation $r$ between them
is the CV for the separation PMF.

In GlueBind the five DoFs are `thetaA`, `thetaB`, `phiA`, `phiB`, `phiC`
(`gluebind.boresch_geometry.DOFS`), and the anchors are either resolved
automatically per replicate (`restraints.boresch.anchors: auto`) or supplied by
hand as an expert override.

## The thermodynamic cycle

The cycle steers the system from the unrestrained bound state to the
unrestrained unbound state in four stages.

1. **Confine conformations.** Apply harmonic restraints to the C$_\alpha$ RMSD of
   the glue-bound receptor and of the target, in the bound state. Cost:
   $\Delta G_c^{bound}$.
2. **Confine orientation.** Apply the five Boresch restraints. Cost:
   $\Delta G_o^{bound}$.
3. **Separate.** Pull the partners apart along $r$ and compute the PMF $W(r)$.
4. **Release.** At large separation, release the orientational restraints
   (analytically, $\Delta G_o^{bulk}$) and then the conformational restraints
   ($\Delta G_c^{bulk}$).

The separation PMF enters through the integral

$$
I^* = \int dr\, e^{-\beta\left[W(r) - W(r^*)\right]},
\qquad \beta = \frac{1}{k_B T},
$$

where $r^*$ is a separation large enough that the partners no longer interact.

The orientational release term is analytical[^boresch][^clark]:

$$
e^{-\beta \Delta G_o^{bulk}} = \frac{1}{8\pi^2}\,\sin\theta_{B,0}
\left(\frac{2\pi}{\beta K_{\theta_B}}\right)^{\!1/2}
\left(\frac{2\pi}{\beta K_{\phi_B}}\right)^{\!1/2}
\left(\frac{2\pi}{\beta K_{\phi_C}}\right)^{\!1/2}
$$

Combining every contribution gives the full expression, in which
$r^\circ$ is the standard-state length defined by
$\tfrac{1}{C^\circ} = \tfrac{4}{3}\pi (r^\circ)^3$:

$$
\begin{aligned}
\Delta G^\circ_{bind} =\;&
-\frac{1}{\beta} \ln\!\left( \frac{3}{r^\circ} I^* \right) \\
&-\frac{1}{\beta} \ln e^{-\beta\left(\Delta G_c^{bulk} - \Delta G_c^{bound} - \Delta G_o^{bound}\right)} \\
&-\frac{1}{\beta} \ln\!\left( (r^*)^2 \sin\theta_{A,0}
\left(\frac{2\pi}{\beta K_{\theta_A}}\right)^{\!1/2}
\left(\frac{2\pi}{\beta K_{\phi_A}}\right)^{\!1/2}
\frac{e^{-\beta \Delta G_o^{bulk}}}{4\pi (r^\circ)^2} \right)
\end{aligned}
$$

### The working form

Defining the separation term and the standard-state correction as

$$
\Delta G_{sep} = -\frac{1}{\beta}\ln\!\left(\frac{3}{r^\circ} I^*\right),
\qquad
\Delta G^\circ_{corr} = -\frac{1}{\beta}\ln\!\left((r^*)^2 \sin\theta_{A,0}
\left(\tfrac{2\pi}{\beta K_{\theta_A}}\right)^{\!1/2}
\left(\tfrac{2\pi}{\beta K_{\phi_A}}\right)^{\!1/2}
\frac{e^{-\beta \Delta G_o^{bulk}}}{4\pi (r^\circ)^2}\right)
$$

and collecting the two RMSD stages as
$\Delta G_{RMSD} = \Delta G_c^{bulk} - \Delta G_c^{bound}$, the result reduces to
a plain sum:

$$
\boxed{\;
\Delta G^\circ_{bind} =
\Delta G_{RMSD} + \Delta G_{Boresch} + \Delta G_{sep} + \Delta G^\circ_{corr}
\;}
$$

with $\Delta G_{Boresch} = -\Delta G_o^{bound}$.

!!! warning "Symmetric systems"
    A further symmetry correction is required when the complex has equivalent
    binding modes related by symmetry. This is rarely applicable to ternary
    complexes and GlueBind does not apply one.

## How the cycle maps onto GlueBind

Every term above is a key in `analysis/analysis.json`:

| Term | Output key | Where it comes from |
| --- | --- | --- |
| $\Delta G_{RMSD}$ | `dg_rmsd` | WHAM PMFs for the RMSD stages, summed over CVs and states |
| $-\Delta G_o^{bound}$ | `dg_boresch` | WHAM PMFs for the five Boresch DoFs |
| $\Delta G_{sep}$ | `dg_sep` | Numerical integration of the separation PMF out to $r^*$ |
| $\Delta G^\circ_{corr}$ | `dg_corr` | Analytical - no sampling |
| $\Delta G^\circ_{bind}$ | `dg_bind` | The sum of the four |

The three sampled CV families map to the `rmsd`, `boresch` and `separation`
groups in the runner tree, each containing one *stage* per CV per state:

- **RMSD** - one stage per `restraints.rmsd_cvs` entry per state, named
  `{name}_{state}` (for example `BD1_bound`, `BD1_bulk`). Each CV must be
  sampled in **both** the bound and bulk states; the confinement free energy
  only cancels if a region is restrained in one and released in the other, so
  a CV present in just one state breaks the cycle and is rejected at config
  validation.
- **Boresch** - five stages, one per DoF. These run **sequentially**: the PMF
  minimum of each DoF is computed and then fixed as a restraint for every later
  DoF, so that each is sampled with the preceding ones already held.
- **Separation** - a single stage along $r$. Its windows are seeded from frames
  captured during a steered MD pull, so the pathway is sampled rather than
  guessed.

### Sign conventions

Signs are handled *inside* the contribution functions in
[`gluebind.analysis.free_energy`][], never in the runners, so that
$\Delta G^\circ_{bind}$ is a literal sum:

- `rmsd_contribution` returns a **positive** value for a bulk (released) stage
  and a **negative** value for a bound (applied) stage, so summing the stages
  yields $\Delta G_c^{bulk} - \Delta G_c^{bound}$ directly.
- `boresch_contribution` returns the **negative** cost of applying a
  bound-state restraint, that is $-\Delta G_o^{bound}$.
- `separation_contribution` returns $\Delta G_{sep}$ including the
  $3 I^* / r^\circ$ prefactor.
- `standard_state_correction` returns $\Delta G^\circ_{corr}$ with
  $\Delta G_o^{bulk}$ already folded in. It assumes a **common force constant
  across all five angular DoFs**, which is why `force_constant` cannot be
  overridden per stage - one $K$ per CV family is both the umbrella strength and
  the strength of the restraint carried into every later stage, so a per-stage
  value would break the cycle or desynchronise the analysis from the simulated
  bias.

### Units

Configuration-facing force constants are in **kcal·mol⁻¹·Å⁻²**. WHAM and all
analysis work in **nm** and **rad**, so spatial CVs and their force constants
are kcal·mol⁻¹·nm⁻² and angular ones kcal·mol⁻¹·rad⁻². The single conversion
point is `analysis/provider.py::wham_units`; nothing else should convert.

The standard state is $C^\circ = 1$ M, taken as a volume of 1660 Å³, giving
$r^\circ \approx 0.7346$ nm. The production temperature is 300 K.

### Uncertainty

Each replicate is scored as a **complete, independent calculation** - its own
legs, its own $\theta_{A,0}$ and $\theta_{B,0}$, its own $r^*$ and its own
analytical $\Delta G^\circ_{corr}$ - and reported in `dg_per_replicate`.
`dg_bind` is the mean over replicates and `dg_bind_sem` their standard error
(`null` for a single replicate).

`dg_bind_sem` is deliberately **not** a quadrature sum of the per-stage SEMs.
Per-stage SEMs are convergence diagnostics for individual PMFs; they do not
capture correlations between legs within a replicate, and treating them as the
overall uncertainty would understate it.

## Practical considerations

**Choosing $r^*$.** The separation PMF must have plateaued by $r^*$, or the
partners are still interacting and $\Delta G_{sep}$ is too negative. GlueBind
defaults $r^*$ per replicate to the largest separation-window centre and
provides `separation_plateau_reached` to check the assumption. A PMF still
climbing at the final window is the most common source of overestimated
affinity - extend the range with `calc.add_windows("separation", ...)` rather
than accepting the number.

**Unsampled gaps.** WHAM emits non-finite values for unsampled bins. These are
mapped to zero weight, which is correct for the margins but not for a hole in
the middle of the integrated range, so contributions reject interior gaps wider
than one window width ($\sqrt{k_BT/k}$) rather than returning a plausible but
wrong number.

**Equilibration.** Spatial CV timeseries are truncated with RED, falling back to
a fixed discard fraction when that fails.

**Partial cycles.** Setting `sampling.run_rmsd_us: false` skips the RMSD stages
entirely. The result is then a *ranking* estimate, not an absolute
$\Delta G^\circ_{bind}$, because the conformational confinement terms no longer
cancel. Setting `sampling.run_separation_us: false` skips SMD and separation,
which is useful for staging work but produces no binding free energy at all.

## References

[^woo]: Woo, H.-J.; Roux, B. *Calculation of absolute protein-ligand binding free
    energy from computer simulations.* PNAS **2005**, 102, 6825-6830.

[^notari]: Notari, F.; Wood, C. W.; Michel, J. *Absolute binding free energy
    calculations for coiled coil topology and oligomerisation state prediction.*
    **2025**.

[^boresch]: Boresch, S.; Tettinger, F.; Leitgeb, M.; Karplus, M. *Absolute
    binding free energies: a quantitative approach for their calculation.*
    J. Phys. Chem. B **2003**, 107, 9535-9551.

[^clark]: Clark, F.; Robb, G. R.; Cole, D. J.; Michel, J. *Automated adaptive
    absolute binding free energy calculations.* J. Chem. Theory Comput.
    **2023**, 19, 3328-3346.
