# ganymede-interior

A readable, tested interior-structure and convection model for **Ganymede**, written from scratch in Python. The aim is a code built around ice physics, not adapted from a silicate-mantle code, and growing step by step towards two-phase (ice–water) convection in the ice shell, the ocean beneath it and the high-pressure ice layer.

> Work in progress. Each stage is checked against an analytic or published benchmark before the next one starts.

## Roadmap

| Stage | Content | Benchmark | Status |
|---|---|---|---|
| 0 | 1D structure: density, gravity, pressure, C/MR² fit | Uniform sphere (analytic) | ✅ |
| 0b | Self-consistent H₂O layer: SeaFreeze phases, conductive ice Ih shell, adiabatic ocean / HP ice | Closed-form k = a/T shell; M and C/MR² recovered | ✅ (PlanetProfile comparison pending) |
| 1 | 1D two-phase compaction (McKenzie equations) | Solitary porosity waves: second-order convergence, c = 2A + 1, mass conservation | ✅ |
| 2 | 2D Stokes convection on a staggered grid, T-dependent viscosity | Analytic Stokes flow (order 2, div v ≈ 0); Blankenbach et al. (1989) 1a and 2a within 0.05 % | ✅ |
| 2d | Real ice Ih: Arrhenius diffusion creep (capped), k = 651/T, equilibrium shell thickness | k(T) conduction analytic; cap-insensitivity; transient = steady; SeaFreeze melting curve | ✅ preliminary |
| 3a | Stokes on PETSc: symmetric saddle point, FGMRES + Schur field split | Analytic Stokes; mesh- and contrast-independent iterations (≤ 11 up to η contrast 10⁸) | ✅ |
| 3b | Native DMStag assembly + geometric multigrid on the velocity block | Matrix identical to SciPy assembly; 4 outer / 6 inner iterations from 32² to 512²; 10/5 at η contrast 10⁸ | ✅ |
| 3c | MPI-parallel runs (`scripts/parallel_stokes.py`) | 1, 2, 4 processes: same iterations, same solution (1e-13) | ✅ |
| 3d | 3D DMStag Stokes (MPI, geometric multigrid) | 3D analytic: order 2.0, div v ≈ 1e-15; 4 outer / 6 inner iterations; 3D = 2D when nothing varies in y (η contrast up to 10⁸); 1 vs 2 processes identical | ✅ |
| 3e | Convection on DMStag (2D): PETSc Stokes + energy, steady Picard, MPI | Identical to the SciPy code (ΔT ≈ 1e-10) for Blankenbach 1a and 2a; 1 vs 2 processes identical | ✅ (correct; not yet optimised) |
| 3f | 3D convection | Busse et al. (1994) 3D benchmark | ⬜ |
| 4a | Water percolation through ice, zero compaction length (Kalousová et al. 2018, Eq. 1c–d), 1D | Exact Riemann solutions (shock and rarefaction), converging with resolution; mass conserved to 1e-15 | ✅ |
| 4b | Temperate-ice energy: melting, freezing, T ≤ T_m (operator split), 1D | Heated half-space (analytic); total energy (sensible + latent) conserved to 1e-11 | ✅ |
| 4c | Non-convecting HP ice column: melt generation, percolation, refreezing | Melt-front arrival vs. energy balance (0.1 %); steady state q_s = conduction + latent heat of extracted water | ✅ |
| 4d′ | 2D two-phase convection prototype (incompressible matrix, upwind advection), Kalousová et al. (2018) setup | Energy conserved to 1e-10 over 19 Myr; top temperate layer 17–18 km vs. her 16 km; basal melting rule reproduces the 1D column; basal layer thinner than a cell | ✅ prototype |
| 4d | Two-phase convection in 2D: mixture Stokes with melt source and bulk-viscosity term, porosity advection, temperate energy | Reproduce Kalousová et al. (2018) reference run | ⬜ |
| 5 | Two-phase ice Ih shell over the ocean: meltwater sinks and drains into the ocean, IAPWS melting curve, k(T), Arrhenius creep, Maxwell tidal heating, ocean-side Stefan diagnostic | Conductive shell (analytic, 0.2 %); Stage 2d convective heat flow held to 0.4 %; tidal heating peaks at η = μ/ω; energy conserved to 1e-12 | ✅ first version |
| 6a | Salty hydrosphere evolution (column): ice Ih shell, two-layer ocean (well-mixed + sinking brine), HP ice; salt rejection at the mushy shell base, freezing-point depression, overturn of the brine layer; radius from mass balance | Liquidus vs SeaFreeze / Kalousová (0.5 K); seawater freezing point; mass to 1e-6; salt to 1e-16; energy to 1e-14 (well-mixed), 1e-2 (brine cycles) | ✅ first version |
| 7a | Stokes in a 2D annulus sector (polar staggered grid, arbitrary radial refinement, variable viscosity, free slip) | Manufactured solution with exact free-slip walls: 2nd order in v_r, v_θ, P on thick and 150 km annuli, uniform and refined grids; div v ≈ 1e-12 | ✅ |
| 7b | Parallel annulus Stokes (PETSc DMStag, geometric multigrid, Schur field split, MPI), ParaView output on the curved shell (`scripts/annulus_stokes.py`) | Matches the direct solver to 1e-6; 1 vs 2 MPI ranks identical; half annulus 150 km, 64×3424 cells in ~5 s on 2 cores | ✅ |
| 7c | Thermal convection in the annulus; spherical-annulus geometry (Hernlund & Tackley 2008) next to the cylindrical one; finite-volume energy equation (`scripts/annulus_convection.py`) | Spherical-annulus Stokes 2nd order (manufactured solution), weighted matrix symmetric to 1e-16; conduction |Nu − 1| = 8.1e-4 → 2.0e-4 → 5.1e-5 (2nd order); heat conserved to round-off; H&T (2008) Ra = 10⁴: Nu and v_rms within ~1 % (5 plumes) | ✅ (SciPy; PETSc next) |
| 8a | Full two-phase mechanics in the annulus: McKenzie (1984) compaction equations (ice velocity, fluid pressure, compaction pressure; bulk viscosity, Darcy flow, deviatoric stress) for water denser than ice (`annulus_twophase.py`) | Manufactured solution: all 4 fields 2nd order, both geometries, thin 150 km sector included; weighted matrix symmetric to 1e-17; compaction column matches a 1D radial reference (solve_bvp) at 2nd order, water conserved to 1e-13; zero-porosity limit gives Stokes back to 1e-11 | ✅ (instantaneous; porosity transport next) |
| 8b | Porosity transport for the two-phase annulus: conservative MUSCL/TVD advection, SSP-RK2 with a two-phase solve at each stage, porosity-dependent K, ζ, η (`annulus_porosity.py`) | Water volume conserved to 1e-16; minmod/upwind keep sharp steps within bounds; Barcilon & Richter (1986) solitary wave, A = 3, 5, 8: speed within 2e-4, shape error 2nd order down to 8e-5 | ✅ |
| 8c | Melting and freezing: enthalpy method (temperature and water fraction from one conserved energy), water carries its latent heat, coupled to the two-phase mechanics with thermal + water buoyancy (`annulus_enthalpy.py`) | Stefan problem (Neumann solution) to 1e-4; energy conserved to 1e-16 with flow, refreezing and buoyancy; refreezing column ends at the exact energy-budget temperature; at the melting point identical to the Stage 8b porosity model to 1e-16 | ✅ |
| 8d | Ganymede's real ice in the two-phase annulus: IAPWS melting point vs pressure, Arrhenius viscosity, k = 651/T, physical permeability, implicit conduction (Newton), permeable ocean base (`ganymede_shell.py`, `scripts/ganymede_shell_run.py`) | Implicit Stefan at 100–400× the explicit step, energy budget to 1e-15; open base exchanges water at zero net volume with the energy budget closed to round-off; 150 km shell run with energy budget ~1e-16 | ✅ (first runs; see below) |
| 8e | Melting/freezing ice–ocean base: Stefan condition for the freezing rate, phase-change (Robin) condition σ_rr = Φ (u_r − V) letting ice cross the base (Deguen et al. 2013), ocean heat flux (`annulus_phasechange.py`) | Manufactured flow through the wall: all fields + wall velocity 2nd order (both geometries, Φ = 0.1 and 10, thin sector); Φ → ∞ gives the impermeable base (∝ 1/Φ); energy budget with ice and water crossing the base to round-off | ✅ (fixed domain; moving base next) |
| 8f | Moving ice–ocean base: the shell thickens/thins with its net freezing rate; conservative regridding by depth; melting point, base temperature and the ice Ih limit follow the depth (`shell_evolution.py`, `scripts/shell_evolution_run.py`) | Regridding conserves energy to 3e-16; full energy budget (walls, water, ice through the base, frozen-on/melted-off layers) closes; thickening/thinning in the right direction | ✅ |

## Numerical method

**Discretisation: finite differences on a staggered grid**, which here is the same thing as a conservative finite-volume scheme. Each cell is a control volume:

```
        v_z (or v_r)                    v_z, v_r : on horizontal / radial faces
     +------^------+                    v_x, v_θ : on vertical / angular faces
     |             |                    P, T, φ, η : at cell centres
v_x  >   P, T, η   >  v_x               τ_xz (τ_rθ), η_node : at cell corners
     |             |
     +------^------+  <- τ_xz, η at the corners
        v_z
```

Every equation is a balance of fluxes through the faces of a cell, so mass and heat are conserved to round-off. Derivatives are central differences between neighbours, which is second order: halving the cell size cuts the error by 4. Every stage checks this.

**Grids.** These are structured, fixed (Eulerian) grids:
- Cartesian boxes in 2D and 3D (Stages 2–5).
- A polar annulus for the curved shell (Stage 7), in two geometries: *cylindrical* (a slice through a cylinder) and *spherical annulus* (Hernlund & Tackley 2008: the equatorial slice of a sphere, with volumes ∝ r² dr dθ, so it behaves like a sphere and not a cylinder).
- The radial spacing can be refined towards the walls.

**No markers.** Temperature, porosity and salinity are all grid fields. That is simple and conservative, but advection smears sharp fronts. Before composition or salt is moved around in 2D, the plan is a TVD (slope-limited) advection scheme or markers.

**Stokes solver.** The matrix is assembled from exact 1D difference operators (sparse Kronecker products). After weighting by cell volumes it is exactly symmetric, a saddle-point system [[K, G], [Gᵀ, 0]]. It is solved either:
- with SciPy's direct solver (small grids), or
- with PETSc: FGMRES with a Schur-complement field split. The velocity block uses CG with geometric multigrid on a DMStag grid hierarchy (Galerkin coarse operators, Chebyshev/Jacobi smoothing); the Schur complement is approximated by −diag(V/η). It runs MPI-parallel.

**Energy.** Finite volumes at cell centres, using the same control volumes as the continuity equation, so the discretely divergence-free velocity carries heat exactly conservatively:
- central advection (second order) for benchmarks; first-order upwind in the two-phase prototypes (Stages 4–5);
- implicit (backward Euler) time steps;
- steady states polished with Picard iterations.

**Two-phase flow.**
- Stage 1 solves the full McKenzie (1984) compaction equations in 1D.
- Stages 4–5 use the zero-compaction-length limit of Kalousová et al. (2018): water moves by Darcy flow driven by the ice–water density difference, and the temperate-ice energy balance (melting, freezing, T ≤ T_m) is split from transport.
- Stage 8a solves the full McKenzie system in the annulus. Unknowns are the ice velocity, the fluid pressure (relative to ice lithostatic) and the compaction pressure. The weighted matrix [[Kv + G E D, G, G], [−D, D K G, 0], [−D, 0, −1/ζ]] is exactly symmetric; Darcy fluxes live on the velocity faces. Porosity must stay above a small background value: at exactly zero porosity, fluid and compaction pressure are no longer separately determined.

**Verification** comes in three kinds:
- exact solutions (manufactured solutions, conduction, Riemann problems), which test the operators themselves;
- published benchmarks (Blankenbach et al. 1989; Hernlund & Tackley 2008; Kalousová et al. 2018);
- conservation identities (mass, heat, salt, energy budgets).

Regression tests (serial = parallel, PETSc = SciPy) come on top; they only show that the code agrees with itself.

## First results (pure-water H₂O layer, self-consistent with M and C/MR²)

| Surface heat flux | H₂O layer | Ice Ih shell | Ocean | HP ice | Phase sequence |
|---|---|---|---|---|---|
| 5 mW m⁻² | 809 km | 111 km | 224 km | 474 km | Ih → liquid → V → VI |
| 15 mW m⁻² | 802 km | 39 km | 455 km | 308 km | Ih → liquid → VI |
| 40 mW m⁻² | 799 km | 15 km | 537 km | 247 km | Ih → liquid → VI |

Gravity fixes the *total* H₂O thickness; the heat flux decides how it splits between ocean and high-pressure ice. Assumptions: conductive (non-convecting) Ih shell, adiabatic ocean and HP ice, no salts.

### Meltwater transport through high-pressure ice (Stage 1)

Porosity waves carry water upward in discrete pulses. For rough ice VI parameters (φ₀ = 1 %, Δρ ≈ 120 kg m⁻³), a wave crosses 300 km of HP ice in ~10³–10⁷ yr depending on grain size (10–0.1 mm). The crossing time depends on permeability only, **not** on ice viscosity, which sets the wave width (compaction length ~10 m – 10 km).

### Convection benchmarks (Stage 2)

| Blankenbach et al. (1989) | Nu (this code) | Nu (reference) | v_rms (this code) | v_rms (reference) |
|---|---|---|---|---|
| 1a: Ra = 10⁴, constant η | 4.8846 | 4.8844 | 42.865 | 42.865 |
| 2a: Ra = 10⁴, η contrast 10³ | 10.061 | 10.066 | 480.63 | 480.43 |

Richardson-extrapolated from 64² and 128² grids.

### Ice Ih shell: how thick is it? (Stage 2d, preliminary)

For each shell thickness D the base sits at the ice Ih melting point at the base pressure (SeaFreeze), the surface at 110 K; viscosity is Arrhenius diffusion creep, k = 651/T, steady 2D convection at 64², aspect 1. The shell is in equilibrium where the heat leaving the top, q_out(D), equals the heat arriving from below, q_in. Ice Ih cannot float deeper than ≈ 156 km: below that the base would be ice III.

![q_out vs shell thickness](figures/shell_equilibrium.png)

Equilibrium thickness (km):

| q_in (mW m⁻²) | 0.1 mm grains | 0.3 mm grains | 1 mm grains |
|---|---|---|---|
| 5 | ≥ 156 (Ih–III limit) | ≥ 156 (Ih–III limit) | 112–123 (bistable)* |
| 10 | ≥ 156 (Ih–III limit) | 107 | 58 (cond.) |
| 15 | 124 | 61 | 39 (cond.) |
| 20 | 86 | 29 (cond.) | 29 (cond.) |
| 30 | 39 | 20 (cond.) | 20 (cond.) |
| 40 | 21 | 15 (cond.) | 15 (cond.) |

\* Around 110–125 km the 1 mm shell has two stable steady states (conductive and weakly convecting, Nu ≈ 1.1); which one it is in depends on its history.

Reading: grain size matters more than heat flux. Fine-grained (0.1 mm) ice convects efficiently, so the shell must grow thick (≈ 90–125 km at 15–20 mW m⁻²) before it loses only what it receives, and at ≤ 10 mW m⁻² it reaches the Ih–III limit. Coarse-grained (1 mm) ice barely convects, and the shell settles at a few tens of km.

Caveats (why "preliminary"): ρ, g, α held fixed through the shell; diffusion creep only (no grain-boundary sliding or dislocation creep); pure water (no salts or NH₃, which lower T_b); no tidal heating; steady states only; 64² grid. Box width checked once: for 0.1 mm grains at 120 km, a box twice as wide (128 × 64, time-dependent run started from the convective state) keeps q_out = 15.45 mW m⁻², identical to aspect 1. Reproduce with `python scripts/shell_equilibrium.py run --grain 0.1` (one grain size, ~20 min) and `python scripts/shell_equilibrium.py plot results/shell_equilibrium.json`.

### Melt in the high-pressure ice layer, without convection (Stage 4c)

The zero-compaction-length model of Kalousová et al. (2018) in a 1D column: 200 km of ice VI, starting at the ocean-interface melting point and heated from below at 20 mW m⁻². The heat from the silicates melts the base, the water rises and refreezes in the colder ice above, and that latent heat warms the ice until a temperate (partially molten) channel reaches the ocean.

![melt front in a conductive HP ice column](figures/hp_column.png)

- The melt reaches the ocean after **15.2 Myr**, exactly as an energy balance predicts (warming the ice up to the melting curve takes almost all of it).
- After that, 99 % of the basal heat (19.8 of 20 mW m⁻²) leaves as meltwater, ≈ 1.4 mm/yr ≈ 1.4 km of water per Myr; only 0.18 mW m⁻² is conducted along the melting curve.
- The temperate ice holds just 1.07 % water, barely above the 1 % percolation threshold: the permeability law, not the heat flux, fixes how wet it is.

This is the no-convection end-member, a test bed for the two-phase pieces. With μ₀ = 10¹⁵ Pa s the layer convects vigorously, which is Stage 4d. Reproduce with `python scripts/hp_column.py`.

### Two-phase convection in the high-pressure ice layer (Stage 4d, prototype)

Kalousová et al. (2018) reference setup in 2D: 200 km of ice VI (aspect 2), 20 mW m⁻² from the silicates, μ₀ = 10¹⁵ Pa s, percolation threshold 1 %, starting at the ocean-interface melting point. Hot plumes rise from the silicate interface; where ice reaches its melting point it melts, the water percolates up and leaves into the ocean, and water that meets colder ice refreezes. 64 × 128 cells (3 km), 19 Myr; the basal melting rule (below) switched on at 15 Myr.

![T − T_m and porosity snapshots](figures/hp_convection_snapshots.png)

![heat budget](figures/hp_convection_budget.png)

| | This model | Kalousová et al. (2018), run 1 |
|---|---|---|
| Statistical steady state reached | ~4 Myr (mean T 311.0–311.2 K from then on) | ~10 Myr |
| Heat leaving as meltwater | 98–99 % of q_s; conduction 0.18 mW m⁻² | "the majority" (conduction ~2 orders of magnitude smaller) |
| Top temperate layer | 16.5–18 km, ~0.9 % water | ~16 km, φ_av ~1 % |
| Interior | ~10 K below the melting point; melt only in plume heads | "well below the melting point"; melt in some plume heads |
| Melting at the silicate interface | ~half the basal heat (10.6 of 20 mW m⁻²) melts ice at the interface; the water refreezes within the first 3 km cell, so the layer is thinner than one cell | thin temperate layer, T_av = T_m, φ ≲ 1 % |

- First melt reaches the ocean after ~0.5 Myr, and after ~4 Myr essentially all the basal heat leaves as meltwater, in bursts as plume heads arrive.
- In a conductive layer (Stage 4c) the same heat takes 15 Myr to open a path to the ocean; convection does it ~30 times faster.
- Basal melting rule: the silicate interface cannot be hotter than its melting point. Where the fixed heat flux would push it above, the interface is held at T_m and the heat the ice cannot conduct away melts ice there (found column by column with an active-set loop; exact energy conservation kept). Without it, the 3 km bottom cell hid an interface ~20 K above melting. With convection switched off, the 2D model with this rule reproduces the 1D column (melt reaches the ocean at 14.97 vs. 15.14 Myr).

Prototype limitations (Stage 4d proper removes them): the ice matrix is incompressible (no volume change on melting, no bulk-viscosity term); first-order upwind advection; 3 km cells (bottom boundary layer barely resolved). The Stokes solve uses the PETSc DMStag multigrid solver (no-slip bottom added): 0.2 s at 64 × 128, 1.1 s at 128 × 256, 6.2 s at 256 × 512, matching the direct solver to 4e-7. Reproduce with `python scripts/hp_convection.py run --t_end 15` then `python scripts/hp_convection.py plot results/hp_convection_ref.pkl --times 1 3 10 19 --phimax 1.5` (continue a run with `--restart`; add `--snap_every 0.1` for animation frames). To look at a run in ParaView: `python scripts/to_paraview.py results/<run>.pkl`, then open `paraview/<run>/run.pvd`.

### Two-phase ice Ih shell over the ocean (Stage 5, first results)

The shell itself as a two-phase layer: an 80 km ice Ih shell (0.3 mm grains, 160 km wide) between a 110 K surface and the ocean, whose interface sits at the ice Ih melting point (IAPWS melting curve). Liquid water is denser than ice Ih, so meltwater sinks: it percolates down and drains into the ocean. Tidal heating follows a Maxwell body (Tobie et al. 2003) with strain-rate amplitude 4 × 10⁻¹¹ s⁻¹, roughly a past high-eccentricity period (e ~ 0.02); present-day Ganymede (~2 × 10⁻¹² s⁻¹) has negligible tidal heating. Spun up for 20 Myr at 2.5 km, then 4 Myr at 1.25 km, 1 Myr at 0.62 km, and the last 0.25 Myr at 0.31 km (512 × 256 cells).

![shell snapshots](figures/shell_xhr_snapshots.png)

![shell heat budget](figures/shell_budget.png)

- Tidal heating (24.8 mW m⁻²) is concentrated in the warm convecting ice beneath a ~25 km stagnant lid. The ice there is pushed to its melting point and a partially molten layer with ~1 % water forms in the lower 5–23 km of the shell (thinnest under the cold downwelling).
- 6.6 mW m⁻² of that heat (27 %) leaves as meltwater draining into the ocean, ≈ 0.6 mm/yr of water; 18.3 mW m⁻² leaves through the surface (Nu ≈ 2.6). The ocean can deliver almost no heat into the shell (−0.4 mW m⁻²: heat actually flows down along the melting curve into the ocean).
- Consequence: the shell is losing ice to the ocean at ~0.6 km/Myr from internal melting, plus whatever heat the ocean supplies to its base. An 80 km shell is not in equilibrium under this tidal heating; it would thin until tidal heating and heat loss balance. That needs the moving base (next step).

Resolution check (time averages over the last part of each stage):

| Cell size | Surface heat flow | Meltwater to the ocean | Partially molten fraction | Wet layer thickness |
|---|---|---|---|---|
| 1.25 km | 18.0 mW m⁻² | 6.2 mW m⁻² | 19.5 % | — |
| 0.62 km | 18.3 mW m⁻² | 6.6 mW m⁻² | 18.9 % | 14.2 km |
| 0.31 km | 18.5 mW m⁻² | 7.2 mW m⁻² | 19.4 % | 14.5 km |

The bulk numbers change by a few percent; finer grids mainly sharpen plume tails, cold drips and the melt front. At 0.31 km a step takes ~3.5 s (warm-started multigrid Stokes, 6 iterations; BiCGSTAB energy solve), i.e. ~4.5 h per Myr on one core; `mpiexec -n 4 python scripts/shell_run.py run ...` splits the Stokes solve between processes (same result to ~1e-7).

Benchmarks: without tidal heating a conductive shell matches the analytic k = a/T solution (0.2 %), and started from the Stage 2d steady state the surface heat flow stays within 0.4 % of Stage 2d. Simplifications: as Stage 4d′ (incompressible matrix, upwind advection), plus constant heat capacity, no melt softening, fixed shell thickness, no salts. Reproduce with `python scripts/shell_run.py run --D 80 --grain 0.3 --edot 4e-11 --nz 32 --t_end 20 --out results/shell.pkl`, then `--restart ... --refine 2` twice (see the script header); ParaView via `python scripts/to_paraview.py results/shell_hr.pkl` (fields include temperature, water content, viscosity, tidal heating and velocity).

### Does a freezing ocean make Ganymede grow? (Stage 6a)

Hypothesis tested: water exchange between the shell and the ocean (purer ice freezes onto the shell, rejected brine sinks) thickens the shell over Gyr, and the volume increase of freezing (ice Ih is lighter than water) expands Ganymede, driving the extension that formed the bright terrain. The catch is the other end of the ocean: high-pressure ice (V, VI) is *denser* than water, and a cooling ocean freezes there too.

Column model of the whole hydrosphere (fixed rock and H₂O + salt mass, radius from the mass balance; SeaFreeze EoS with the liquidus resolved to 0.01 K; NaCl-like salt with ideal freezing-point depression; heat loss through the shell from the Stage 2d convection results; rock heat flux decaying from 30 mW m⁻² with a 2 Gyr e-folding time). Sinking brine forms a stratified layer on the ocean floor that only conducts heat; the floor then has its own heat balance. The layer overturns when it is no longer saltier than the ocean above.

![radius evolution](figures/hydro_evolution.png)

| Case | Shell | HP ice | Radius change | Areal strain |
|---|---|---|---|---|
| well-mixed, 10 g/kg, 3.15 Gyr | 15 → 146 km | 271 → 570 km | −11.4 km | −0.87 % |
| well-mixed, 50 g/kg, 2.9 Gyr | 15 → 133 km | 283 → 534 km | −8.6 km | −0.66 % |
| well-mixed, 100 g/kg, 1.8 Gyr (eutectic) | 15 → 99 km | 297 → 435 km | −3.4 km | −0.26 % |
| brine sinks (3× saltier), 1.5 Gyr | 15 → 101 km | 271 → 402 km | −3.8 km | −0.29 % |
| brine sinks (10× saltier), 1.5 Gyr | 15 → 99 km | 271 → 404 km | −4.2 km | −0.32 % |
| brine sinks, layer convects (Nu 100), 1.5 Gyr | 15 → 99 km | 271 → 409 km | −4.9 km | −0.37 % |
| brine sinks, 1 % of salt kept in ice, 1.5 Gyr | 15 → 100 km | 271 → 401 km | −4.3 km | −0.33 % |

- In every case Ganymede **contracts** as its ocean freezes: the HP-ice floor grows two to three times as much as the ice Ih shell, and per kilogram the two volume changes are similar and opposite.
- Sinking brine does what the hypothesis needs locally: it insulates and dissolves the HP-ice floor. But the rock heat that dissolves the floor also dilutes the brine layer with meltwater, and it overturns every few Myr. Averaged over these cycles the effect is small (≤ 1 km over 1.5 Gyr).
- This matches the published view that refreezing an internal ocean causes little net area change (Squyres 1980; Showman et al. 1997; Bland et al. 2009).

Not in this model, and possible ways out: an early Ganymede with no HP ice yet (or HP ice melted during a resonance passage, Bland et al. 2009); MgSO₄ instead of NaCl (different phase behaviour, e.g. Vance et al. 2014); local rather than global extension, from stresses in a thickening shell and pressurisation of the ocean beneath it. Reproduce with `python scripts/hydro_evolution.py run <label> --f_sink 1 --out results/<file>.json` and `python scripts/hydro_evolution.py plot results/hydro_*.json`.

### Convection in the curved shell (Stage 7c)

The annulus now convects. The test case is the Hernlund & Tackley (2008) **spherical annulus**: basal heating, isoviscous, Ra = 10⁴, inner radius 1.22 and outer radius 2.22 (in shell thicknesses). The half annulus is computed with free-slip, insulating side walls, which are mirror planes of the full-annulus flow; the figure mirrors it.

![Ra = 1e4 spherical annulus](figures/annulus_ht_ra1e4.png)

| Planform (plumes in the full annulus) | Grid (half annulus) | Nu | v_rms |
|---|---|---|---|
| 5 | 32 × 256 | 4.187 | 38.02 |
| 5 | 64 × 512 | 4.212 | 38.17 |
| 5 | 128 × 1024 | 4.219 | 38.21 |
| 5 | extrapolated | **4.221** | **38.22** |
| 4 | 64 × 512 | 4.163 | 40.62 |
| 6 | 64 × 512 | 4.120 | 34.81 |
| Hernlund & Tackley (2008) | 32 × 256 per 2π | 4.18 | 37.7 |

- The 5-plume state matches the published values to about 1 %. The reference was computed on a grid 4× coarser in θ than our coarsest run, so a percent-level offset is within its own accuracy.
- The changes between grids shrink 4× per refinement (0.026 → 0.006 in Nu), which is second-order convergence.
- **The planform matters more than the resolution:** 4, 5 or 6 plumes give Nu between 4.12 and 4.21, and v_rms between 34.8 and 40.6. So any comparison has to state the plume count. MILEVA's published 4.05 / 35.0 is close to our 6-plume state.
- In every steady run the bottom and top Nusselt numbers agree to round-off, which checks heat conservation through the whole shell.

Reproduce with `python scripts/annulus_convection.py --nr 64 --plumes 5`, and the figure with `python scripts/plot_annulus_convection.py --nr 64`. The cylindrical annulus is `--geometry cylindrical` (`--r_in 0.4327` gives H&T's scaled cylinder).

### Two-phase mechanics in the curved shell (Stage 8a)

The annulus now solves the full McKenzie (1984) equations:
- ice moves by Stokes flow with a deviatoric stress, so it can compact;
- water moves through it by Darcy's law;
- a compaction pressure, set by a bulk viscosity, resists the ice compacting or dilating.

Water is denser than ice, so it drains downwards. This is the instantaneous part (velocities and pressures for a given porosity). Porosity transport comes next.

Checks, all in both the cylindrical and the spherical-annulus geometry:

| Test | Result |
|---|---|
| Manufactured solution (compacting flow, variable η, ζ, K), half annulus and thin 150 km sector, uniform and refined grids | ice velocity, fluid pressure and compaction pressure all converge at 2nd order |
| Symmetry of the volume-weighted matrix | 2e-17 |
| Compaction column: uniform porosity, impermeable walls, compaction length 0.1 of the shell | matches a 1D radial reference (`solve_bvp`, tol 1e-11) at 2nd order (1e-4 at 128 cells); water flux = −ice flux to 1e-13; no spurious lateral flow |
| Zero-porosity limit (K = φ³, ζ = η/φ) | ice velocity → Stokes solution ~1000× per decade of φ, down to 1e-11 |

### Porosity waves (Stage 8b)

Porosity now evolves. It is carried by the ice and changes as the ice compacts or dilates, following d(φ)/dt + div(φ v) = div v in conservative form. The flux uses a MUSCL reconstruction with a slope limiter. Time stepping is second-order strong-stability-preserving Runge–Kutta, with the two-phase system re-solved at each stage. Because the mass equation makes div v = −div q exactly on the grid, the total water volume is conserved to round-off.

The standard test for full two-phase codes is a **solitary porosity wave** (Barcilon & Richter 1986): a pulse of extra water that travels without changing shape, at speed 2A + 1 for amplitude A (permeability ∝ φ³, constant viscosities). Here it sinks, because water is denser than ice.

![solitary wave](figures/solitary_wave_annulus.png)

| Amplitude | Cell size (compaction lengths) | Speed (exact) | Speed error | Amplitude error | Shape error |
|---|---|---|---|---|---|
| 5 | 0.4 | 11.0046 (11) | 4e-4 | 1.3e-3 | 2.5e-3 |
| 5 | 0.2 | 11.0006 (11) | 6e-5 | 3.5e-4 | 6.7e-4 |
| 5 | 0.1 | 10.9997 (11) | 3e-5 | 1.0e-4 | 2.0e-4 |
| 5 | 0.05 | 10.9995 (11) | 5e-5 | 3e-5 | 7.6e-5 |
| 3 | 0.1 | 7.0002 (7) | 3e-5 | 7e-5 | 1.9e-4 |
| 8 | 0.1 | 16.997 (17) | 2e-4 | 8e-5 | 9e-5 |

Errors are measured after the wave has travelled 15 compaction lengths. The spherical annulus gives the same numbers. Three things matter for the test itself, not the code:
- the column must be long (100 compaction lengths), because porosity piles up at the impermeable base and rises towards the wave;
- it must sit at a large radius (10⁶), because in a curved column the background porosity can't be exactly uniform;
- the background porosity must be small (10⁻⁵), because the analytic wave assumes φ → 0 while the model keeps the (1 − φ) terms. At φ₀ = 10⁻⁴ that alone shifts the speed by 5e-4.

Reproduce with `python scripts/solitary_wave_annulus.py --dz 0.4 0.2 0.1 0.05`, and the figure with `python scripts/plot_solitary_wave.py`.

### Melting and freezing (Stage 8c)

Temperature and water content now come from one conserved quantity, the enthalpy H = θ + φ/St (St = cΔT/L):
- below the melting temperature θ_m the ice is cold and dry;
- at θ_m it is temperate and holds water φ = St (H − θ_m);
- above θ_m + 1/St it is all water.

Melting and freezing need no extra terms: they happen when H crosses θ_m. Energy moves with the ice (MUSCL/TVD) and by conduction, and the Darcy flux carries the water's sensible and latent heat (upwind, only out of cells that hold water). Mechanics are the Stage 8a system, with buoyancy from temperature (Ra) and from water (B < 0, water is denser). In the water flux, permeability at a face is the harmonic mean of the two cells, so no water leaves a dry cell. Time stepping is explicit SSP-RK2.

| Test | Result |
|---|---|
| Stefan problem (ice at the melting point, hot base; Neumann solution), St = 0.5, 1, 2 | melt front within 1e-4 to 2e-4 and water temperature within 1e-4 at 200 cells; converges, irregularly as usual for enthalpy methods (the front jumps cell to cell) |
| Temperate layer (5 % water) over cold ice, insulated, water draining | all water refreezes; energy conserved to 8e-16; final temperature −0.22500 ± 2e-5, the exact energy-budget value |
| Warm wet blob in cold ice, Ra = 10⁴, water buoyancy, spherical annulus | energy conserved to 2e-16 |
| Everything at the melting point | porosity identical to the Stage 8b model to 4e-16 (both geometries) |

Explicit time steps are limited by conduction (Δt ∝ Δr²). Stage 8d adds an implicit conduction step that removes this limit.

### Ganymede's real shell (Stage 8d)

The two-phase enthalpy model now runs with Ganymede's ice physics (`ganymede_shell.py`), all taken over from Stage 5:
- **melting point** from the IAPWS ice Ih curve at the overburden pressure: 252.4 K at the 150 km base, 272.9 K at the surface;
- **viscosity**: Arrhenius diffusion creep, contrast capped at 10⁸, optional melt weakening; bulk viscosity = η/φ;
- **permeability** k = 10⁻⁹ φ² m², water viscosity 1.8 mPa s; **conductivity** 651/T;
- **buoyancy** from temperature and from water (water is denser than ice Ih);
- **optional tidal heating**, off by default because present-day Ganymede has none.

Conduction is now **implicit**: backward Euler, with Newton iterations on the piecewise-linear temperature–enthalpy relation, split from transport. Time steps are no longer tied to Δr². The Stefan test still converges at 100–400× the explicit limit, Newton needs at most 20 iterations, and energy budgets close to 1e-15.

**The ocean base** is permeable for water: fluid pressure equals the ice overburden there. The ice itself can't cross it. Ice and water are incompressible and the domain is fixed, so the equations force the **net** water flow through the base to be zero. Water leaves the shell in some places and ocean water enters in others. That's an exchange, not drainage. Net drainage needs a base that can itself melt and freeze (a phase-change boundary). That isn't built yet.

**Compaction length.** With these permeabilities and a bulk viscosity η/φ, the compaction length at 1 % water is about 3 km (0.3 mm grains) to 10 km (1 mm). That's resolvable on a 150 km shell, so the full two-phase equations matter here, not only their zero-compaction limit. Water percolates at ~17 m/yr, which crosses the shell in ~10 kyr. Wherever there is water, it sets the time step.

**First run: present-day shell, no tidal heating** (150 km, 0.3 mm grains, 30° sector, 6 km cells, conductive start):

| t (Myr) | q surface (mW/m²) | q base (mW/m²) | v_rms (mm/yr) | mean T (K) | water | closest approach to melting above the base |
|---|---|---|---|---|---|---|
| 0.4 | 3.4 | 4.0 | 0.6 | 168.7 | 0 | −11.6 K |
| 10 | 3.4 | 9.1 | 30 | 174.6 | 0 | −9.0 K |
| 20 | 3.6 | 8.6 | 43 | 179.9 | 0 | −8.0 K |
| 40 | 4.3 | 8.1 | 59 | 188.5 | 0 | −7.9 K |

Energy budget ~1e-16 throughout. The shell convects under a conductive lid and warms its interior; the surface heat flow is still catching up with the base. No water forms anywhere: the ice stays about 8 K below its melting point, even in the hottest rising plumes.

**This is expected, and it matters for the resurfacing idea.** Ice Ih melts at a *lower* temperature under pressure. Ice rising from the warm base reaches lower pressure, where its melting point is *higher*, so it moves *away* from melting. That's the opposite of rock, which melts as it rises. Without a heat source (tidal heating in the past, impacts) or water coming in from the ocean side (a mush or brine at the base), convection by itself keeps an ice Ih shell dry above its base.

Reproduce (about 1.2 s per step; the full spin-up is a few hours on one core): `python scripts/ganymede_shell_run.py --grain_mm 0.3 --nr 24 --t_end_myr 300 --out results/ganymede_shell_dry`.

### A melting and freezing base (Stage 8e)

The ice–ocean interface is now a phase boundary:
- **Freezing rate from the heat budget (Stefan condition).** V = St (q_ice − q_ocean): heat conducted from the interface into the ice freezes ocean water onto the shell; heat delivered by the ocean melts it.
- **Ice can cross the base.** Following Deguen et al. (2013), dynamic topography that the flow would push into the ocean is erased by melting and freezing on a time scale τ. That gives σ_rr = Φ (u_r − V) with Φ = Δρ g τ. The ice velocity on the base is a new unknown, its row is this condition, and σ_rr is extrapolated to the wall at second order. Φ → ∞ is the old impermeable base.
- **Energy.** Freshly frozen ice enters dry at the base temperature; melting ice leaves with its own enthalpy; water still exchanges with the ocean.
- **The domain is fixed.** The mechanics use the local deviation of the freezing rate from its mean, and the mean is recorded as the shell's net thickening rate. Letting the base actually move is the next step.

| Test | Result |
|---|---|
| Manufactured compacting flow crossing the base (shear-free), exact freezing rate, Φ = 0.1 and 10, both geometries, half annulus and thin 150 km sector | ice velocity, wall velocity, fluid and compaction pressure all 2nd order |
| Φ → ∞ | impermeable base recovered, difference ∝ 1/Φ (1e-14 at Φ = 10¹⁴) |
| Wet blob, buoyancy, permeable melting/freezing base, ocean heat flux | energy changes only by what crosses the walls, to round-off |

**τ matters.** With τ = 1 kyr, convective stresses push ice through the base at up to 17 cm/yr. Melting that fast needs ~1.6 W/m², far beyond any ocean heat flux, so it's unphysical. Erasing metres of topography made by ~0.1 MPa stresses with ~0.05 W/m² of heat-flux contrast takes ~100 kyr–1 Myr. The runs use τ = 100 kyr.

**Ganymede shell with a melting/freezing base** (restart from the steady dry run of Stage 8d; 150 km, 0.3 mm grains, τ = 100 kyr):

![melting and freezing base](figures/ganymede_shell_pc.png)

- **Exchange with the ocean.** Beneath warm upwellings the ocean freezes onto the shell; beneath cold downwellings the shell melts into the ocean, at ±1–1.8 km/Myr locally. The convecting shell cycles ice through its base. This is the kind of shell–ocean exchange the resurfacing idea needs; with salt, the frozen-on ice would be the purer phase.
- **Net freezing.** The heat conducted up from the base (7.0 mW/m²) freezes the ocean at **+0.68 km/Myr** if the ocean delivers no heat, and **+0.30 km/Myr** if it delivers 4 mW/m² (a uniform ocean flux shifts the net rate but not the local pattern). At that rate the shell keeps thickening until its basal heat flow drops to the ocean's.
- **Heat flow and convection** are unchanged from the impermeable base (q_surface 6.3, q_base 7.0 mW/m², v_rms 89 mm/yr). The shell stays dry: no tidal heating means no water.

Reproduce: `python scripts/ganymede_shell_run.py --grain_mm 0.3 --nr 24 --t_end_myr 10 --phase_tau_kyr 100 --restart results/ganymede_shell_dry.npz --out results/ganymede_shell_pc`, then `python scripts/plot_ganymede_shell.py results/ganymede_shell_pc.npz --out figures/ganymede_shell_pc.png`.

### The shell grows and shrinks (Stage 8f)

The base now moves with the net freezing rate of Stage 8e. Every quarter-cell of movement the grid is rebuilt for the new thickness and the energy is carried over by depth below the fixed surface:
- overlapping parts are transferred exactly;
- newly frozen ice enters dry at its melting temperature;
- melted-off ice gives its energy to the ocean.

The melting-point profile and the base temperature follow the depth. **An ice Ih shell can't be thicker than ~156.8 km here**: deeper, the overburden passes the ice Ih–III–liquid triple point (~209 MPa), and the base would turn into ice III. Over whole runs, including the regridding, the energy budget closes to ~1e-16.

Two runs from the steady dry 150 km shell of Stage 8d (0.3 mm grains, τ = 100 kyr, no tidal heating):

![shell thickness](figures/shell_evolution.png)

| Ocean heat flux | What happens |
|---|---|
| 4.7 mW/m² (≈ radiogenic heat of Ganymede's rock today) | the ocean freezes on at ~0.24 → 0.18 km/Myr; the shell reaches the **ice Ih limit (156.8 km) after ~34 Myr** and can't thicken further as ice Ih |
| 9 mW/m² | the base melts at ~0.15 km/Myr; 143.1 km after 45 Myr, still thinning towards the thickness whose basal heat flow matches the ocean's |

**What this means for expansion.** Freezing water into ice Ih adds volume: about 8 % of the frozen layer for pure water, up to ~16 % for a dense brine. Freezing the 6.8 km this shell has room for raises the surface by only ~0.5–1 km, which is ~0.04–0.08 % of surface area. Resurfacing by global expansion needs ~1–8 % (Bland et al. 2009; Collins 2008). A 150 km ice Ih shell sits close to its pressure limit and can't grow much. For comparison, a shell that started ~20 km thick and froze all the way to the limit would add ~137 km of ice, raising the surface by ~10–20 km (~0.8–1.6 % of area). That's comparable to the lower estimates, so an early, thin shell is where this mechanism could matter. Freezing below the ice Ih limit makes high-pressure ices, which contract the moon instead (Stage 6a). So shell growth alone is unlikely to drive the expansion. What the model does show is a vigorous local exchange through the base (Stage 8e), which with salt is where brine and pure ice get separated.

Reproduce: `python scripts/shell_evolution_run.py --q_ocean_mW 4.7 --t_end_myr 45 --restart results/ganymede_shell_dry.npz --out results/shell_evo_q4.7` (and `--q_ocean_mW 9`), then `python scripts/plot_shell_evolution.py results/shell_evo_q4.7.json results/shell_evo_q9.json`.

## Install

```bash
pip install -e ".[dev,eos]"
conda install -c conda-forge petsc petsc4py mpi4py   # for Stages 3 and 7b
# macOS: prefer Open MPI (MPICH's network layer can fail at shutdown):
# conda install -c conda-forge "mpi=*=openmpi" openmpi mpi4py petsc4py
pytest              # fast tests (~25 s)
pytest -m slow      # 128² Blankenbach 2a run and the 200 km HP column (~1 min)
```

## Layout

```
src/ganymede/   model code
tests/          benchmarks as unit tests
notebooks/      one notebook per stage, worked through cell by cell
```

## License

MIT
