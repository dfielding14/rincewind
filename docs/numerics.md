[Rincewind](../README.md) · [Manual](README.md)

# One timestep on a moving mesh

Let a spherical cell expand into uniform gas at rest. It must gain exactly enough mass to leave the density unchanged. This fixes the area to use in the flux through a moving face. If the cold shell takes many short steps while the hot bubble takes one long step, both sides of their common face must still agree on how much mass, momentum and energy crossed it.

We follow one update of the [wind equations](physics.md), then ask how finely the moving mesh samples the cooling layer.

## What a cell carries

We divide the domain into $N$ spherical cells. The faces of cell $i$ are at $x_-$ and $x_+$, ordered by increasing radius. [`volumes` and `centers`](../rincewind/radial.py) give its volume and volume centroid,

$$
V_i=\frac{4\pi}{3}(x_+^3-x_-^3),\qquad
r_i=\frac{\int r\,dV}{V_i}
=\frac{3}{4}\frac{x_+^4-x_-^4}{x_+^3-x_-^3}.
$$

[`initial_state`](../rincewind/wind.py) stores the gas variables as shell integrals. With wind mass fraction $X_{\mathrm{w},i}$ and $\Phi_i=\Phi(r_i)$,

$$
U_i=\left(m_i,\ m_i v_i,\ \frac{P_iV_i}{\gamma-1}+\frac{m_iv_i^2}{2}+m_i\Phi_i,\ m_iX_{\mathrm{w},i}\right).
$$

Write $F$ for the rate of transport through a whole face, positive toward larger $r$. In the hydro step,

$$
\frac{dU_i}{dt}=F_- - F_+ + S_i.
$$

$S_i$ includes geometry, gravity and injection. Each unit of injected mass brings its local $\Phi_i$ in addition to the supplied gas energy. Summing the update over cells cancels every internal flux provided both cells use the same $F$.

For a single fluid with cooling and conduction, [`_split_step`](../rincewind/advance.py) advances the state in the following order, with $h=\Delta t/2$.

$$
\mathrm{cool}(h)\ \to\ \mathrm{conduct}(h)\ \to
\mathrm{hydro}(\Delta t)\ \to\ \mathrm{conduct}(h)\ \to\ \mathrm{cool}(h).
$$

This symmetric ordering is called Strang splitting. Only hydro moves the faces. The thermal operations change internal energy at fixed mass, volume and velocity.

## How much gas crosses a moving face?

Suppose a face moves from $x$ to $y$ at speed $w=(y-x)/\Delta t$. Its swept volume determines its mean area,

$$
\bar A w\Delta t=\frac{4\pi}{3}(y^3-x^3)
\quad\Longrightarrow\quad
\bar A=\frac{4\pi}{3}(x^2+xy+y^2).
$$

In uniform gas at rest the mass flux is $-\rho\bar A w$. The cell therefore gains

$$
\Delta m_i=\rho\Delta t(\bar A_+w_+-\bar A_-w_-)=\rho\Delta V_i.
$$

This is the **geometric conservation law**. [`hydro_step`](../rincewind/advance.py) uses the same swept volume in both Runge–Kutta stages.

### Reconstruct the gas on either side

[`reconstruct`](../rincewind/radial.py) applies piecewise linear reconstruction (PLM) to the cell values $q_i=(\rho_i,v_i,P_i,X_{\mathrm{w},i})$. For each face at $x_f$ we write

$$
q_{i,f}=q_i+\delta q^{\mathrm{eq}}_{i,f}+\sigma_i(x_f-r_i).
$$

Subtract the expected background change from each difference to a neighboring centroid and divide by the separation. For each variable, the minmod limiter keeps the slope of smaller magnitude if the two slopes agree in sign and sets it to zero otherwise. We restore the background change $\delta q^{\mathrm{eq}}_{i,f}$ at the face. If either face gives nonpositive density or pressure, the cell drops the slope term.

At a radiative shock, a large velocity jump can leave very little internal energy in a cold cell. We bound the kinetic energy associated with the slope alone,

$$
\frac{[\sigma_v(x_f-r_i)]^2}{2}\le\frac{P_i}{(\gamma-1)\rho_i}.
$$

This changes only the extrapolation to the face. The stored energy stays fixed.

### Solve in the face frame

The Riemann solver [`hllc`](../rincewind/riemann.py) sees velocities $v_L'=v_L-w$ and $v_R'=v_R-w$. It bounds the fan of waves by $s_L=\min(v_L'-c_L,v_R'-c_R)$ and $s_R=\max(v_L'+c_L,v_R'+c_R)$, where $c^2=\gamma P/\rho$. The two intermediate states share a contact speed $s_\ast$ and pressure $P_\ast$. Momentum conservation gives

$$
P_\ast = P_L+\rho_L(s_L-v_L')(s_\ast-v_L')
    = P_R+\rho_R(s_R-v_R')(s_\ast-v_R').
$$

If both bounding waves move in the same direction, the upwind state supplies the flux. Otherwise the sign of $s_\ast$ selects the intermediate state. The solver switches to the two-wave HLLE flux if the contact falls outside the open interval $(s_L,s_R)$ or $P_\ast\le0$.

Let $(f_m',f_p',f_E')$ be the resulting mass, momentum and gas energy fluxes per unit area in the face frame. `hllc` transforms momentum and energy back to the lab frame. Then [`face_fluxes`](../rincewind/radial.py) adds the fluxes of potential energy and wind mass.

$$
\begin{aligned}
F_m &= \bar A f_m',\\
F_p &= \bar A(f_p'+w f_m'),\\
F_E &= \bar A(f_E'+w f_p'+\tfrac12 w^2 f_m')+\Phi(x_f)F_m,\\
F_{\mathrm{wind}} &= X_{\mathrm{w,upwind}} F_m.
\end{aligned}
$$

At a contact moving with the face, $f_m'=f_E'=0$ and $f_p'=P_\ast$. The mass flux vanishes, yet the gas on the inside does work at the rate $\bar A wP_\ast$ on the gas outside.

### Advance the cell and its neighbors

Let $\mathcal L(U,x)$ denote the flux difference plus sources on the grid with faces $x$. After the first two thermal operations, [`hydro_step`](../rincewind/advance.py) uses a second-order Runge–Kutta method (RK2). It predicts a state on the moved grid $y$ and averages the two rates,

$$
\begin{aligned}
U^{(1)} &= U^0+\Delta t\,\mathcal L(U^0,x),\\
U^{\mathrm{hydro}} &= U^0+\frac{\Delta t}{2}
\left[\mathcal L(U^0,x)+\mathcal L(U^{(1)},y)\right].
\end{aligned}
$$

The [boundary fluxes and radial impulse](outputs.md) use the same stage weights.

## How gravity and the boundaries enter

Integrate the [geometric pressure term](physics.md#where-does-the-geometric-pressure-term-come-from) $2P/r$ and gravity $-\rho\,d\Phi/dr$ over the shell volume $dV=4\pi r^2\,dr$. Inside the halo $d\Phi/dr=v_{\mathrm{circ}}^2/r$, so [`rate`](../rincewind/radial.py) evaluates the following radial momentum source before we add wind injection,

$$
S_p=\int_{x_-}^{x_+}\left(8\pi rP-4\pi r\rho v_{\mathrm{circ}}^2\right)dr.
$$

For uniform pressure, write $A_\pm=4\pi x_\pm^2$ for the face areas. The pressure contribution to the rate of change of radial momentum is

$$
\underbrace{P(A_--A_+)}_{\mathrm{face\ fluxes}}
+\underbrace{\int_{x_-}^{x_+}8\pi rP\,dr}_{\mathrm{geometric\ source}}
=P(A_--A_+)+P(A_+-A_-)=0.
$$

On a moving mesh the code uses the same mean areas in both terms, so the cancellation still holds.

**A stratified halo.** In local isothermal equilibrium, $d\ln P=-d\Phi/T_i$ with $T_i=P_i/\rho_i$. We use the factor $\exp(-\Delta\Phi/T_i)$ for the equilibrium changes in density and pressure at both faces and neighboring centers. The difference of the corresponding face pressure forces supplies the background part of $S_p$. A linear pressure perturbation contributes $\sigma_P[2V_i-r_i(A_+-A_-)]$, obtained by integrating $8\pi r\sigma_P(r-r_i)$.

[`halo_offsets`](../rincewind/radial.py) drops the isothermal extrapolation if the gas is supersonic in the frame of the galaxy, $v_i^2>\gamma T_i$, or if any of these potential differences exceeds $T_i$ in magnitude. We then evaluate the gravitational force as $F_g=-\rho_i v_{\mathrm{circ}}^2(\bar A_+-\bar A_-)/2$.

**Why stop at Mach 1?** Write $H=T/(d\Phi/dr)$ for the scale height. In a steady flow with $H\ll r$, momentum and mass conservation give

$$
\frac{d\ln P}{dr}\simeq-\frac{1}{H(1-\mathcal M^2)}\qquad(\mathcal M<1).
$$

Here $\mathcal M$ is the adiabatic Mach number if the gas does not radiate and the isothermal one if radiation fixes its temperature. We test the adiabatic value. The cold inflow at $S=10$ exceeds Mach 10, and switching to the isothermal test moved the contact by less than 0.05% at 512 cells. Below Mach 1 the gradient is closer to the hydrostatic $-1/H$ than to zero. Above it the pressure and density change only over a distance of order $r$. A hydrostatic extrapolation there changes the mass flux through a face by a fraction of about $\tfrac38(\Delta r/H)^2$. On an uneven mesh the error differs between neighboring faces and gas piles up. In the cold inflow at $S=10$, where $H=0.016r$, this error [moved the time of shell formation](../study/convergence.md#shell-formation-in-the-cold-inflow).

The energy flux already carries $\Phi F_m$. [`halo_gravity`](../rincewind/radial.py) subtracts the rate of change of $m_i\Phi_i$ to find the power available to the gas,

$$
W=F_{m,-}(\Phi_--\Phi_i)-F_{m,+}(\Phi_+-\Phi_i)-m_i\dot\Phi_i.
$$

The last term accounts for motion of the volume centroid. In cold supersonic gas, excess kinetic power $v_iF_g-W$ can consume the thermal energy in less than a cell crossing time. If it exceeds $E_{\mathrm{th}}|v_i|/\Delta r_i$, the solver adjusts the momentum source subject to $F_g\le0$. The energy flux stays fixed.

**Physical boundaries.** [`face_fluxes` and `inflow_fluxes`](../rincewind/radial.py) set the boundary fluxes. Uniform runs reflect at the inner face and transmit at the outer one. In a cooling flow, supersonic accretion leaves freely. For subsonic accretion the Riemann problem against the steady inner state supplies the incoming acoustic characteristic. The sink cannot inject gas.

At the outer face, let $(\rho_0,v_0,P_0)$ be the steady reservoir state. If the interior supplies pressure $P$ and the gas flows inward, imposing the reservoir entropy and mass flux gives $\rho=\rho_0(P/P_0)^{1/\gamma}$ and $v=\rho_0 v_0/\rho$. Outflow leaves freely.

## The thermal half-steps

The shell heat capacity is $C_i=m_i/(\gamma-1)$ in code units. Radiation removes energy from a cell. Conduction transfers it to a neighbor. Changes in density and heat exchange during cooling are sources of splitting error.

### Cooling through a table break

For $\Lambda=A T^\alpha$, the isochoric equation $C_i\dot T=-V_i\rho_i^2\Lambda$ gives $\dot T=-bT^\alpha$ with $b=(\gamma-1)\rho_i A$. Integrating over $h$ within one interval gives

$$
bh=\int_{T_1}^{T_0}\frac{dT}{T^\alpha}
=\begin{cases}
(T_0^{1-\alpha}-T_1^{1-\alpha})/(1-\alpha), & \alpha\ne1,\\
\ln(T_0/T_1), & \alpha=1.
\end{cases}
$$

Insert the lower temperature of the interval for $T_1$ to find the time to the next break. If there is time left, [`Cooling.cooled`](../rincewind/physics.py) continues down the table. It stops at $T_{\mathrm{cut}}$ and leaves colder gas alone. The shell radiates $C_i(T_0-T_1)$ over the whole cooling operation.

### Why a steady inflow needs special treatment

A steady cooling flow radiates even though each cell stays at a fixed temperature. With [Bernoulli parameter](physics.md#how-does-a-sonic-radius-fix-the-accretion-rate) $B$, its energy flux is $F_E=-\dot M_{\mathrm{cf}}B$. The net power entering a cell is therefore

$$
L_i=F_{E,-}-F_{E,+}=\dot M_{\mathrm{cf}}(B_+-B_-).
$$

Cooling a cell before advecting this power would change the pressure seen by the Riemann solver. In a wind-off control with a single power law, [`hydro_step`](../rincewind/advance.py) subtracts $L_i$ from the energy rate. `thermal_step` adds the power back in both half-steps. The cooling operation in each half-step gives $C_i\Delta T=hL_i-\Delta E_{\mathrm{rad}}$.

In hot cells, [`reservoir`](../rincewind/inflow.py) sets a fixed weight on $V_i\rho_i^2\Lambda$ so its initial value equals $L_i$, including in a cell spanning the cutoff. For a nonzero slope the solver estimates the midpoint temperature using the net power and evaluates the loss there. The energy available above the cutoff, including $hL_i$, bounds the loss.

For momentum, [`rate`](../rincewind/radial.py) likewise reconstructs departures from the steady flow and uses the difference of the steady momentum fluxes for its reference force. The unperturbed, nonconducting control then stays steady to roundoff. Perturbations still evolve. The [perturbation test](validation.md) follows a density enhancement as the inflow carries it inward.

### Conduction between neighboring cells

Let $G_{ij}$ be the heat transferred per unit time per unit temperature difference through the face between cells $i$ and $j$. For the background and mixing terms, put $k_i=\kappa_i+\rho_iD$. The same heat passes through both half-cells, so their thermal resistances add. For $r_i < x_f < r_j$,

$$
G_{ij}^{\mathrm{bg}}=\frac{4\pi x_f^2}{(x_f-r_i)/k_i+(r_j-x_f)/k_j}.
$$

If either $k$ vanishes this contribution is zero. For electron conduction, [`conductance`](../rincewind/physics.py) integrates the temperature dependence between the two cells,

$$
G_{ij}^{\mathrm{cl}}=\frac{4\pi x_f^2\kappa_0}{r_j-r_i}
\frac{2}{7}\frac{T_j^{7/2}-T_i^{7/2}}{T_j-T_i}.
$$

The last two factors approach $T_i^{5/2}$ as $T_j\to T_i$. We apply any [saturation limit](physics.md#where-does-heat-go) to this electron contribution and add it to $G_{ij}^{\mathrm{bg}}$.

With the conductances fixed, define $(LT)_i=C_i^{-1}\sum_{j=i\pm1}G_{ij}(T_j-T_i)$. [`conduct`](../rincewind/physics.py) uses a singly diagonally implicit Runge–Kutta scheme (SDIRK2). Both stages use the same tridiagonal matrix with $a=1-1/\sqrt{2}$,

$$
\begin{aligned}
(I-ahL)T^{(1)} &= T^0,\\
(I-ahL)T^{(2)} &= T^0+(1-a)hLT^{(1)}.
\end{aligned}
$$

For a callable conductivity or Spitzer conduction, an implicit step of duration $h/2$ first estimates the midpoint temperatures used to build $L$. If the stage-averaged electron flux exceeds the predicted saturation limit, the solver returns the excess from the receiving cell to the donor. Each face transfers equal and opposite energies, so with insulated ends $\sum_i C_iT_i$ stays fixed during conduction.

## Which cells need short steps?

[`timestepper`](../rincewind/advance.py) calls `wave_limits` to compute the timestep limit from the signal speed relative to the two moving faces,

$$
\Delta t_{{\mathrm{wave}},i}=C_{\mathrm{CFL}}
\frac{\Delta r_i}{c_{s,i}+\max(|v_i-w_-|,|v_i-w_+|)}.
$$

In the innermost cell of a powered wind we also impose $\Delta t\le C_{\mathrm{CFL}}\Delta r/v_{\mathrm{w}}$ with $v_{\mathrm{w}}=\sqrt{2\dot E_{\mathrm{w}}/\dot M_{\mathrm{w}}}$. The mesh limits how far the faces may move. The step ends no later than the next requested output time.

**Thermal limit.** For each cell take the largest of the radiated fractions $\Delta E_{\mathrm{rad}}/(C_iT_{\mathrm{before}})$ and the conductive changes $|\Delta T|/T_{\mathrm{before}}$, checking each operation in each half-step separately. Call this maximum $f_i$. Even when conduction replaces all the heat lost to radiation, both changes count.

The default limit is $f_i\le0.05$. After an accepted step of duration $\Delta t_i$, the next proposal is at most $0.045\Delta t_i/f_i$ for $f_i>0$. Tightening `thermal_limit` lowers the target in proportion. A failed trial halves the retry factor. The solver also checks for finite physical states, positive density and pressure, wind fractions in bounds to roundoff and ordered faces.

### Subcycling and flux correction

Let $\delta t$ be the smallest cell limit. The candidate fine region covers all cells with limits below $2\delta t$ and, once a cold band forms, the swept gas and wind contact. Its interior spans `n//2` cells with thermal refinement and `n//3` otherwise. If the region fits outside the source with room for its buffers, and the exterior can advance at least $3\delta t$, the solver can take a large step of up to $16\delta t$. Otherwise the whole grid shares one step. Wind-off controls always use a shared step.

1. **Predict the exterior.** Inside `timestepper`, [`subcycle`](../rincewind/advance.py) merges the fine interior into one temporary shell, replacing $\sum_i m_i\Phi_i$ with $m_{\mathrm{merged}}\Phi(r_{\mathrm{merged}})$ to preserve the gas energy. Leave five overlap cells on each side between this shell and the two faces where the solutions will join.
2. **Advance the fine region.** The inner function [`substep`](../rincewind/advance.py) recomputes the timestep until the interior and its overlap reach the exterior time. Five more guard cells on each side interpolate between old and predicted exterior states. All faces follow the same paths on both levels. Both levels use the physical $R_{\mathrm{t}}$ in $\Phi$, and only the physical boundary sees the reservoir.
3. **Match the fluxes.** Replace the interior and overlap with their fine solution. At each joining face form the difference between the time integrals of the fine and predicted fluxes,

$$
\delta I=\sum_k F_{{\mathrm{fine}},k}\Delta t_k-F_{\mathrm{pred}}\Delta t.
$$

This correction is called **refluxing**. [`subcycle`](../rincewind/advance.py) subtracts $\delta I$ from the exterior cell at the inner join and adds it to the exterior cell at the outer join. An excess outward flux leaves the first cell and enters the second. The fluxes include potential energy and wind mass. `cuts` adds the conducted heat. Each conduction solve has insulated ends. Outward conduction through the inner join equals the heat lost by all cells to its left. At the outer join it equals the heat gained by all cells to its right.

A failed synchronization discards both tentative updates and their history rows. The retry uses a single timestep for the whole mesh.

## Where the mesh puts the cells

![Spherical wind schematic showing the reverse shock, wind tracer contact, cold shell, cooling layer, forward shock and cell faces near the two thermal interfaces.](figures/shell-structure.png)

*Schematic, not to scale.* Follow the ambient gas from right to left in the shock frame. It crosses the forward shock and cools on its way to the outer edge of the cold shell (green). At the inner edge (orange), conduction brings heat from the shocked wind. The dotted line marks the wind tracer contact, which can lie between the two thermal interfaces.

For the fixed source of a powered wind, [`grid`](../rincewind/mesh.py) normally allocates $\lfloor N/4\rfloor$ logarithmically spaced cells in a cooling flow or $\max(2,\lfloor N/32\rfloor)$ uniform cells in a static atmosphere. The exterior faces can move. The swept fluxes carry gas across them without a separate remapping step.

### Follow the wind tracer

[`tracer_contact`](../rincewind/mesh.py) finds the contact radius $R_{\mathrm{cd}}$ as the outermost downward crossing of $X_{\mathrm{w}}=1/2$, interpolated between cell centroids. The saved `contact` is NaN if there is no crossing. A crossing inside $R_\star$ tells us little about the size of an external bubble.

In a moving run, the central face $c=x_{\lfloor N/2\rfloor}$ follows the exterior contact. Let $a=|v_{\mathrm{cd}}|+c_s$ and let $\Delta r$ be the cell width just outside $c$. To correct drift over two local crossing times, [`follow_contact`](../rincewind/mesh.py) requests

$$
w_c=v_{\mathrm{cd}}+\operatorname{clip}\left(\frac{R_{\mathrm{cd}}-c}{\tau},-a,a\right),
\qquad \tau=\frac{2\Delta r}{a}.
$$

The face can reverse direction. During launch and fallback we keep a buffer of $0.05\min(R_\star,R_{\mathrm{t}}-R_\star)$ outside the source. If the contact is absent or inside the buffer, the face relaxes back to the buffer edge. The other moving faces stretch with $c$ and relax toward a quartic grading with the same target spacing on either side. The source and outer boundary stay fixed.

### Follow the two thermal interfaces

With `--field-cells` enabled, a compressed layer can take priority over the tracer. [`shell_bounds`](../rincewind/mesh.py) estimates the shock radius $R_s$ from the outer edge of the last cell outside the source with $X_{\mathrm{w}}<1/2$ and $\rho>1.1\rho_0(r)$. Here $\rho_0(r)$ is the undisturbed density at the current radius. This proxy can differ from the [shock located by the velocity and pressure jumps](outputs.md#identify-the-forward-shock).

The mesh begins to follow the hot compression peak in swept gas when $\rho/\rho_0>4.1$ and the cooling time falls below the age. Once a dense band drops below $1.5T_{\mathrm{cut}}$, we select the band containing the largest compression among cold swept cells, including contiguous cold, dense wind material.

Inside `redistribute`, [`shell_motion`](../rincewind/mesh.py) sets the targets for two faces. While the band has a hot inner neighbor and ends inside the grid, the central face follows the inner temperature drop. The second face follows the outer temperature rise when it lies inside the swept gas. If the band ends at the shock proxy or the gas just outside it is cold, the second face targets the outer face of the compressed band. The inner edge keeps its Field spacing target through this transition. A limit on the closing speed protects the $\lfloor N/10\rfloor$ cells between the two faces.

**Inner edge.** To estimate the Field length, balance conduction over a distance $\lambda_F$ against radiation just above the cutoff. Estimate the edge density using the pressure on the hot side,

$$
\frac{\kappa_{\mathrm{eff}}T_{\mathrm{cut}}}{\lambda_F^2}
\simeq \left(\frac{P_{\mathrm{hot}}}{T_{\mathrm{cut}}}\right)^2\Lambda(T_{\mathrm{cut}}^+)
\quad\Longrightarrow\quad
\lambda_F=\frac{\sqrt{\kappa_{\mathrm{eff}}T_{\mathrm{cut}}^3/\Lambda(T_{\mathrm{cut}}^+)}}{P_{\mathrm{hot}}}.
$$

[`field_length`](../rincewind/mesh.py) uses the combined conductivity at $T_{\mathrm{cut}}$, with the local temperature gradient for the Spitzer limiter. For a formed shell the target $h_F$ is the finer of the graded spacing at the current radius and $\lambda_F/N_F$, where $N_F$ is `--field-cells`.

**Postshock cooling layer.** Take the upstream state to be $(\rho_1,v_1)$. In a thin steady layer behind a shock moving at $V_s$, mass conservation gives $\rho_i(V_s-v_i)=\rho_1(V_s-v_1)$. Eliminate $V_s$ to estimate how far each cell's gas travels in one cooling time,

$$
\ell_i\simeq
\frac{\rho_1|v_i-v_1|}{\max(\rho_i-\rho_1,0.1\rho_1)}
\frac{T_i}{(\gamma-1)\rho_i\Lambda(T_i)}.
$$

[`cooling_scales`](../rincewind/mesh.py) samples the upstream state two cells beyond the shock proxy where possible. The denominator floor bounds the speed estimate at weak compression. Let $N_c$ be the requested number of cells per cooling length (`--cooling-cells`). From the outer face $r_b$ of the cold band to $R_s$, `layer_spacing` requests

$$
h_i=\max\left(h_F,\min\left[
\frac{\ell_i}{N_c},\ \frac{2(R_s-r_b)}{N_{\mathrm{layer}}},
h_F+\frac{2.5(r_i-r_b)}{N_c}
\right]\right).
$$

The three inner terms target the cooling length, keep cells across a slowly cooling layer and limit how rapidly spacing grows away from the cold gas. The floor $h_F$ limits the timestep cost. The function [`cooling_layer`](../rincewind/mesh.py) inside `redistribute` sets target faces at equal increments of $\int dr/h_i$. If the requested count exceeds the layer budget $N_{\mathrm{layer}}$, given by `n//4 - n//10 - n//32`, it scales up the spacings together, reserving a buffer ahead of the shock.

### Resolve the conductive precursor

When a forward shock pulls away from the cold gas, increasing $N_F$ can leave the spacing at the shock almost unchanged. With $\kappa=\rho D$, [`precursor_scale`](../rincewind/mesh.py) looks for the outermost sharp compression of swept ambient gas. Across a candidate face $j$, velocity, pressure and density must decrease outward. Gas must enter supersonically and leave subsonically in the frame of the jump. This rejects a large velocity drop near the cold edge when a separate shock lies farther out. For overlapping stencils or a continuous decline in pressure and velocity, the mesh uses the largest velocity jump across the stencil. Two unresolved shocks can still merge. Parcel passages use the separate [shock diagnostic](outputs.md#identify-the-forward-shock).

In a steady, strong shock the upstream temperature excess decays over roughly

$$
\ell_{\rm pre} = \frac{(\gamma-1)D}{V_{\rm fs}-v_1}.
$$

The factor $\gamma-1$ converts the heat conductivity per unit density to the diffusivity of temperature at fixed density. The shock can outrun the cold gas. For mesh placement we estimate its speed from mass conservation between downstream cell $d=j-2$ and upstream cell $u=j+2$,

$$
V_{\rm fs} = v_u + \frac{\rho_d(v_d-v_u)}{\rho_d-\rho_u}.
$$

We first estimate $\ell_{\rm pre}$ with $v_1=v_u$, then sample $v_1$ five trial lengths ahead of the jump, at least as far out as cell $u$. The relative speed is bounded below by the sound speed in cell $u$. Check the estimate against the shock trajectory when the jump is broad or varies rapidly.

Set `--precursor-cells` to $N_p>0$ to request spacing $\ell_{\rm pre}/N_p$ on both sides of the jump. The cooling layer gets half of the fine cells outside the cold band. If this share is too small the mesh stretches the middle of the layer while keeping fine spacing near both ends. The separate shock band is inactive until a shell forms and whenever the jump is missing or the band does not fit.

The target band begins at least one thermal length plus $\max(0.25,1/N_p)\ell_{\rm pre}$ behind the jump. Its inner end must clear both the cold gas and its tracking face. A retreating shock can cross into the coarser cooling layer while the grid adjusts. Where the radial extent and cell budget allow, the mesh reserves up to one more thermal length behind the jump. This extra buffer uses at most half the remaining gap to the shell and leaves at least as many fine cells ahead as behind.

The forward shock can move inward while the cold shell expands. The gas can then cross the moving grid faster than it enters the shock. Let $w_j^{(0)}$ be the mesh velocity at the jump due to shell motion alone. To move the fine band, `motion` inside [`redistribute`](../rincewind/mesh.py) uses the faster of the two crossing speeds,

$$
u_{\rm move}=\max\left(V_{\rm fs}-v_1,\ \left|v_{j+2}-w_j^{(0)}\right|\right).
$$

The response time is the shorter of the shell's exterior relaxation time and $\ell_{\rm pre}/u_{\rm move}$. The speed limit for correcting the grid is the larger of $u_{\rm move}$ and $1.5$ times the shell speed scale, plus the distance from each face to its target divided by the shell relaxation time. The shell speed scale is the larger of the absolute gas velocity at the inner edge and $\sqrt{T_{\mathrm{cut}}}$. Only the grid motion uses $u_{\rm move}$. The physical length $\ell_{\rm pre}$ still uses the inflow speed in the shock frame.

For a convergence test hold $N_F$, $N_c$ and the physical parameters fixed while doubling $N_p$. Measure the widest cell intersecting one thermal length on **each** side of the detected jump, together with the spacing at the cold edge. The requested resolution alone cannot establish convergence. Switching from zero to positive $N_p$ also changes the cooling layer budget and the rate at which exterior faces move.

### Resolve the initial inflow

With `--inflow-cells`, [`inflow_focus`](../rincewind/mesh.py) concentrates faces near the radius $r_c$ where the undisturbed inflow reaches $T_{\mathrm{cut}}$. For $N_{\mathrm{in}}$ cells per inflow cooling length the target is

$$
\Delta r\simeq\frac{|v_r|T_{\mathrm{cut}}}
{N_{\mathrm{in}}(\gamma-1)\rho\Lambda(T_{\mathrm{cut}}^+)}.
$$

The concentration extends from $0.94r_c$ to $1.22r_c$ with tapered edges and uses at most 60% of the available cells. It fades as the mesh overtakes it. The shell and its cooling layer take priority. If $r_c$ lies inside the fixed source, a powered wind borrows `n//8` cells from the free wind. A flow that stays hot everywhere keeps its original grading.

With precursor refinement enabled, the inflow concentration can otherwise pull the future outer shell face beyond the shock before a shell forms. Starting at launch, we preserve the grading out to that face or the inner taper of the inflow concentration, whichever comes first. We leave half the logarithmic core width for the taper. The inflow keeps its original cell allowance, taken gradually from the remaining exterior mesh.

[`grid`](../rincewind/mesh.py) can also apply this option without conduction and on a stationary mesh. For a `--fixed` comparison omit `--field-cells`. The fixed exterior of a powered run is logarithmic in a cooling flow and uniform in a static atmosphere. A wind-off control starts with logarithmic spacing throughout.

> **Conservation and resolution need separate checks.** The swept volume fixes how much gas a moving face collects, and refluxing makes both neighbors use the same integrated flux. The finite cell budget can still leave the cooling layer unresolved. Scale both thermal targets with $N$ and [check the actual widths](validation.md), including $\ell_i/\Delta r_i$ and the number of cells across the warm layer.
