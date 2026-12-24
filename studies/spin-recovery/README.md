# Recovering a synthetic spin system

[Initial Conditions](../../README.md)

**Synthetic result.** We recovered three hidden spins, their connections and a one-step memory law from a synthetic autoregressive teacher. The clean experiment checks the inverse equations under favorable assumptions. With 1% measurement noise, the median relative error in the memory coefficients rose to 43%.

[Motivation](#from-geometry-to-computation) · [Fourier analogy](#what-would-a-fourier-transform-of-computation-do) · [Spin dynamics](#why-use-spins) · [Extraction](#extracting-the-lattice) · [Results](#synthetic-recovery) · [Reproduction](#reproduction)

## From geometry to computation

Michael Sharpe's [*The Platonic Manifold*](https://github.com/project-89/platonic-manifolds/blob/main/papers/the_platonic_manifold/main.pdf) motivates the question. Sections 3–5 construct representations from relational data, fit an orthogonal alignment using paired examples, and inject aligned vectors into frozen language models. Section 8 relates a projected attention update to a directed oscillator field and describes the limits of that interpretation.

A successful injection leaves the rest of the transformer in place. We want to know how much of that remaining computation a smaller system can perform on its own.

| Question | Evidence we would need |
| --- | --- |
| Do two systems represent similar objects? | A map fitted on one set of objects aligns unseen ones. |
| Can a smaller system reproduce a computation? | It predicts the teacher's internal updates and outputs on new sequences, then continues with its own state. |
| Do the systems implement the same mechanism? | Corresponding changes to internal components produce corresponding effects on held-out examples. |
| Is the lattice cheaper? | It wins at matched quality after counting the token table, readout, memory, solver and initialization. |

Our route is to infer dynamics from ordinary generation, then use the recovered laws to test for a shared mathematical structure. Direct conversion of weights would be a stronger result. The algebra below starts from observations.

### A running example

An [induction circuit](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) can complete the pattern **A B … A → B**. A candidate lattice should bind a previously unseen pair, retain it through distractors, then recover the successor when A reappears. If the first B changes to C, the retrieved successor should change too.

A static similarity between A and B cannot explain arbitrary new pairings. The order of events, the update rule and the lifetime of the binding all matter. This makes induction a useful first target with a simple direct-memory baseline.

## What would a Fourier transform of computation do?

The discrete Fourier transform finds coordinates in which cyclic shifts act independently. The FFT is an efficient algorithm for computing that transform. We can borrow the idea of finding coordinates that simplify an operation. The method below has no general FFT runtime guarantee.

For a cyclic shift on $N$ samples, an eigenfunction obeys $\phi(n+1)=\lambda\phi(n)$. Iterating around the cycle gives $\lambda^N=1$. The resulting basis is

```math
\phi_k(n)=\exp(2\pi i k n/N).
```

For a deterministic state update $s^+=F(s)$, ask instead how a scalar measurement changes. The composition operator $\mathcal U\phi=\phi\circ F$ is linear in the measurement even when $F$ is nonlinear. Whenever $\phi(F(s))=\lambda\phi(s)$,

```math
\phi(s_t)=\lambda^t\phi(s_0).
```

For a nonzero eigenvalue, its magnitude sets the growth or decay per step and its argument sets the phase advance. This is the starting point of [Koopman analysis and extended dynamic mode decomposition](https://arxiv.org/abs/1408.4408).

There are two reasons to allow interactions between modes.

1. **Token order matters.** Each token $a$ defines its own update $F_a$. A simultaneous diagonalization on a faithful shared representation would make those updates commute there. If swapping two tokens changes the result, independent diagonal modes cannot represent the whole computation. Averaging over the sampling policy would also lose information about which token triggered a change.
2. **A simple nonlinear law can have an infinite linear expansion.** Take a unit complex state $z$ with the discrete rule $z^+=z^2$. For $\phi_k(z)=z^k$, composition sends $\phi_k$ to $\phi_{2k}$. An invariant linear space containing $\phi_1$ on the whole circle must contain every harmonic with index $1,2,4,8,\ldots$. One complex variable and a multiplication suffice for the nonlinear update. This example illustrates the cost of insisting on linear evolution. The doubling map is not a continuous Gilbert flow.

A useful reduced basis would therefore give a short rule for each coordinate in terms of other retained coordinates. For example, a quadratic model might have

```math
z_i^+=\sum_j A_{ij}(a) z_j+\sum_{j,k}B_{ijk}(a)z_jz_k.
```

Restricting each site to $k$ neighbors bounds the number of quadratic coefficients per site by order $k^2$ for a fixed input parameterization. A dense vocabulary-dependent coefficient table could erase those savings. The experiment below uses a shared token feature table and a more constrained family of updates.

## Why use spins?

A unit vector $m_i\in\mathbb R^3$ carries two orientational degrees of freedom. With a field $H_i$, scalar damping $\alpha$ and $\gamma>0$, the local Landau–Lifshitz–Gilbert equation reads

```math
\dot m_i=-\gamma m_i\times H_i+\alpha m_i\times\dot m_i.
```

Use $m\times(m\times H)=m(m^\top H)-H$ to solve for the derivative.

```math
\dot m_i=\frac{\gamma}{1+\alpha^2}
\left[\alpha(I-m_im_i^\top)H_i-m_i\times H_i\right].
```

The first term moves the spin toward its field along the sphere, as in spherical alignment models. The second rotates it around the field. Both terms are tangent, so the spin length stays constant. With passive damping, a conservative time-independent field cannot supply sustained energy. In our proposed model the token stream drives the system.

### Two kinds of coupling and a separate memory term

An exchange matrix $J$ couples states through the field. A Gilbert tensor $A$ couples their rates of change. For the instantaneous model $\dot m_i=-\gamma m_i\times H_i+m_i\times(A\dot m)_i$ and $H=-\nabla E$, taking the inner product of each velocity with its driving field gives

```math
\frac{dE}{dt}=-\frac{1}{\gamma}\dot m^\top A\dot m\leq 0
\qquad (A=A^\top\succeq 0).
```

[Reyes-Osorio and Nikolić](https://arxiv.org/abs/2312.09140) derive spatially nonlocal damping for magnetic systems. Spatial nonlocality can act instantaneously. A [time-retarded kernel](https://arxiv.org/abs/2504.17769) adds dependence on earlier states. Our proposed discrete model treats these effects separately.

For example, on a periodic one-dimensional chain choose $A=\alpha_0 I+\beta L$, where $L$ is the nearest-neighbor graph Laplacian. Acting on a spatial Fourier mode gives

```math
\alpha(k)=\alpha_0+4\beta\sin^2(k/2).
```

Two coefficients specify a whole damping spectrum. Under small deviations from a uniform aligned state, translation-invariant scalar couplings and a stable, unforced mode with frequency scale $\Omega_k>0$, the transverse coordinate $\psi_k$ can obey

```math
(1-i\alpha_k)\dot\psi_k=i\Omega_k\psi_k,\qquad
\dot\psi_k=\frac{\Omega_k(-\alpha_k+i)}{1+\alpha_k^2}\psi_k.
```

With this convention the decay rate divided by the nonzero precession frequency gives $\alpha_k$. This inversion assumes identifiable spatial modes and unaliased temporal frequencies. Token-driven, nonlinear dynamics can mix modes. We have no reason to assign a spatial ordering to transformer features in advance.

## Extracting the lattice

The proposed sequence is to identify predictive coordinates, account for discarded state, test for hidden spheres, and fit the interactions between the recovered sites. Each stage has a failure condition. A failed geometry test is useful evidence even if a generic small recurrent model predicts well.

### 1. What must a retained state preserve?

Let the teacher state $s_t$ include the information needed to continue from a prefix. It emits $p_t=\pi(s_t)$ before drawing $a_t\sim p_t$ and updates via $s_{t+1}=F(s_t,a_t)$. Record a fixed-dimensional causal feature vector $x_t=\chi(s_t)$ and a target $y_t$ that includes any internal circuit outputs we wish to preserve. One final-layer activation may omit the relevant cache state. Keep model weights and sampling policy fixed. Use token index for time. Layers inside one forward pass can have different functions and parameters, so concatenating layer outputs does not establish a time-invariant trajectory.

| Logged object | Purpose |
| --- | --- |
| $x_t$ | Current measurements such as residual-stream vectors, head outputs and cache summaries. |
| $p_t$ | Next-token distribution available before drawing the next token. |
| $a_t$ and $u_t=e(a_t)$ | Actual sampled token and its input features for the transition to the next state. |
| $y_t$ | Chosen quantities to reproduce, such as a head's write to the residual stream or a logit difference. |

For a proposed reduced state $z=\Phi(s)$, including any finite memory, exact deterministic token-driven evolution on the covered states requires

```math
\Phi(s)=\Phi(s')\quad\Longrightarrow\quad
\begin{cases}
\pi(s)=\pi(s'),\quad y(s)=y(s'),\\
\Phi(F(s,a))=\Phi(F(s',a))\quad\text{for each supported } a .
\end{cases}
```

On a set closed under these token updates, this condition is also sufficient. Choose any representative of each equivalence class to define the readout and transition. The implications ensure the result is independent of that choice. Induction over token steps then gives equality of the observable process. A different internal mechanism can still produce identical outputs.

Let $W_t=(a_t,\ldots,a_{t+H-1})$. For log loss, the minimum expected price of discarding state information is

```math
\min_q E\,D_{\rm KL}(P(W_t\mid s_t)\Vert q(W_t\mid z_t))=I(W_t;s_t\mid z_t).
```

To see this, insert $P(W_t\mid z_t)$ in the log ratio. The first term is conditional mutual information and the remaining expected KL is minimized at $q=P(W_t\mid z_t)$. In the same way, the best squared transition error equals $E\,\mathrm{tr}\,\mathrm{Cov}(z_{t+1}\mid z_t,a_t)$. These population identities set targets. A single finite trace with unique states can give misleadingly low in-sample errors. The next step uses a tractable approximation.

### 2. A closed-form starting basis from logged features

Construct a column vector $f_t$ of prediction targets. Use scaled log odds, selected internal reads, or future observations paired with the paths that produced them, for example $e(a_t)\otimes y_{t+1}$. Suppose $b_t$ is a hidden sign and $a_t$ an independent fair sign token. Let $y_{t+1}=a_t b_t$. Then the conditional mean of $y_{t+1}$ alone is zero, while $a_ty_{t+1}=b_t$. Future data belong on the training target side only. Never include a sampled token in the state used to predict its own distribution.

Center features and targets on the training interval. Write $C_{ab}=\mathbb E[ab^\top]$ for centered columns $a,b$ and estimate these moments from trace averages. Set $w_t=C_{xx}^{-1/2} x_t$ on the supported covariance subspace. For $Q^\top Q=I_r$, $z_t=Q^\top w_t$, minimize $E\Vert f_t-Dz_t\Vert^2$. Expanding and setting the derivative to zero gives

```math
D^*=C_{fw}Q,\qquad
\mathcal L^*=\mathrm{tr}(C_{ff})-\mathrm{tr}(Q^\top C_{wf}C_{fw}Q).
```

For $C_{wf}=U\Sigma V^\top$, choose the first $r$ columns of $U$ as $Q$. Equivalently, the directions in the original coordinates solve

```math
C_{xf}C_{fx}v_i=\sigma_i^2 C_{xx}v_i,\qquad
v_i^\top C_{xx}v_j=\delta_{ij}.
```

Each retained direction reduces the optimal linear prediction loss by $\sigma_i^2$. A high-variance direction can score poorly if it does little to predict the target. For a related approach using gradients to measure sensitivity, see [Otto, Padovan and Rowley](https://arxiv.org/abs/2207.14387).

**Choosing the rank**

Use the spectrum to propose several candidate ranks. Compare them on a separate validation interval using the actual recurrent model from Sections 4–6. Count all memory needed to make the reduced update accurate. A nonlinear signal carried only by a product of two independent centered variables can disappear from these correlations. Include appropriate product or delay features and test their value on later data. When feature dimension approaches the sample count, use a training-only rank cap or regularized regression. The unregularized formula assumes nonsingular covariance on its support.

Use chronological splits with gaps large enough to avoid overlapping prediction windows. A single run probes the behavior of one sampling policy. It cannot resolve unvisited transitions or distinguish laws that agree on all visited states.

### 3. What integrating out a variable does

A coordinate can be unnecessary for the current readout yet essential for future updates. Consider a linear system with retained vector $r_t$, omitted vector $h_t$ and token feature $u_t$. The letters here denote blocks of the linear update, independent of the spin couplings introduced later.

```math
r_{t+1}=Fr_t+Gh_t+Bu_t,\qquad
h_{t+1}=Cr_t+Dh_t+Eu_t .
```

Iterating the second equation and substituting gives

```math
r_{t+1}=Fr_t+Bu_t+GD^t h_0+
\sum_{\ell=1}^{t}GD^{\ell-1}(Cr_{t-\ell}+Eu_{t-\ell}).
```

The history terms have explicit kernels $GD^{\ell-1}C$ and $GD^{\ell-1}E$. They can be tiny even when the omitted variable itself has high variance. They can also be important when its effect is delayed. If $\Vert D\Vert \leq\rho<1$ and $\Vert Cr_t+Eu_t\Vert \leq M$, omitting lags above $L$ costs at most $\Vert G\Vert  M \rho^L/(1-\rho)$ in the one-step forcing, excluding the initial condition term. This bound applies to one step under a contraction assumption. Errors can accumulate across a rollout. A recurrent scalar can be cheaper than storing many lags. Compare retaining it, dropping it, and replacing it by memory. A nonlinear reduction can induce state- and path-dependent memory. See [Lin et al. on learning Mori–Zwanzig operators from time series](https://arxiv.org/abs/2101.05873).

| Validation outcome | Candidate decision |
| --- | --- |
| Removing a coordinate has negligible effect over the required horizon. | Drop it. |
| A few lag terms restore accuracy after removal. | Integrate it out and keep the compact kernel. |
| The history buffer costs more than the original state, or errors keep growing. | Keep the coordinate explicitly. |
| A coordinate matters only through a product with another variable. | Test joint features before removing either one. |

### 4. Finding sites inside an unknown coordinate system

Assume a candidate rank $r=3n$ with

```math
z_t=c+R m_t,\qquad m_t=(m_{1t},\ldots,m_{nt}),\qquad \Vert m_{it}\Vert =1
```

for some invertible real $R$. These are $3n$ ambient coordinates with $2n$ instantaneous orientational degrees of freedom. Count additional history separately. The test requires the product of spheres to be visible through an affine change of coordinates.

Let $P_i$ select site $i$ by a block diagonal projector. Each site supplies a polynomial relation

```math
(z_t-c)^\top H_i(z_t-c)-1=0,\qquad H_i=R^{-\top}P_iR^{-1}.
```

Build the rows $[1,z_t^\top,(z_{tj}z_{tk})_{j\leq k}]$. There are $(r+1)(r+2)/2$ columns. A right null vector is a polynomial $z^\top H z+b^\top z+d$ vanishing on the training points. Halve the off-diagonal polynomial coefficients when building symmetric $H$.

On the full product of unit spheres these are exactly the $n$ independent degree-two constraints. In spin coordinates, flip the sign of a single spin. The odd part must vanish for every choice of the other spins, which forces its linear term and cross-site blocks to vanish. A symmetric quadratic form constant on a whole unit sphere must be a scalar multiple of the identity. Its eigenvectors all have the same quadratic value. Thus only the norms and the compensating constant remain. A finite sample must be sufficiently varied to leave exactly this nullspace. With $r=9$ there are 55 polynomial coefficients. With exactly three independent constraints the design has rank 52. With fewer than 52 rows the true three-dimensional nullspace cannot be isolated by this method, even without measurement noise.

Take two combinations of the recovered quadratic matrices $S\succ0$ and $T$, with the matching linear coefficient $b_S$. Recover $c=-S^{-1}b_S/2$. In the unknown spin frame

```math
S=R^{-\top}\mathrm{diag}(s_i I_3)R^{-1},\qquad
T=R^{-\top}\mathrm{diag}(t_i I_3)R^{-1}.
```

Solving $Tv=\lambda Sv$ and substituting $w=R^{-1}v$ gives $(t_i-\lambda s_i)w_i=0$ in each block. Consequently the generalized eigenvalues are $t_i/s_i$, each repeated **three times** if the ratios are distinct.

```math
\mathrm{spec}(T,S)=
\left(\frac{t_1}{s_1},\frac{t_1}{s_1},\frac{t_1}{s_1},\ldots,
\frac{t_n}{s_n},\frac{t_n}{s_n},\frac{t_n}{s_n}\right).
```

With $S$-orthonormal eigenvectors $V$, each block of $V^\top S(z_t-c)$ equals $\sqrt{s_i}$ times a rotated or reflected spin, up to permutation. Divide each block by its training mean radius. Fix handedness using the sign of the diagonal damping blocks if the model justifies that convention.

**What would count as evidence?** Require stable triples, nearly constant radii **before** per-sample normalization, and predictive accuracy on later data. Learn the basis from training data only. Compare against covariance-matched Gaussian and phase-randomized controls for a real experiment. A shortage of rows creates artificial null vectors. The example in this note searches random combinations for a positive definite $S$. At larger sizes, prefer a constrained fit such as maximizing the minimum eigenvalue subject to unit trace within the span. The quadratic feature matrix alone has order $r^2$ columns. For $r=768$ that means 296,065 columns. Start with a low predictive rank or small candidate groups before attempting a dense singular value decomposition (SVD).

The same argument predicts eigenvalue multiplicity $d$ for an affine mixture of unit spheres in $d$ ambient dimensions. Test multiple proposed block sizes on independent data. A successful sphere test with $d\ne 3$ would require a different update law. The ordinary vector cross product below assumes three dimensions.

### 5. Estimating interaction laws

Choose one token as the time unit. We choose a discrete Gilbert update with a Cayley transform on each sphere. A sampled trajectory does not uniquely specify a continuous-time generator. Recover a tangent increment from consecutive unit spins by

```math
c_i=m_{it}^\top m_{i,t+1},\qquad
v_{it}=\frac{2(m_{i,t+1}-c_i m_{it})}{1+c_i}.
```

Exclude antipodal pairs, and treat near-antipodal steps as poorly conditioned. The inverse map is

```math
m_{i,t+1}=\frac{(1-\Vert v_{it}\Vert^2/4)m_{it}+v_{it}}{1+\Vert v_{it}\Vert^2/4}.
```

Orthogonality $m_{it}^\top v_{it}=0$ gives exact norm preservation. Write $[m]_\times x=m\times x$. Let $C_t$ be block diagonal with blocks $[m_{it}]_\times$ and set $u_t=e(a_t)$ for a shared, fixed token feature table. One candidate law is

```math
v_t=C_t\left[-Jm_t-Bu_t+A v_t+\sum_{\ell=1}^L K_\ell v_{t-\ell}\right].
```

Here $J,B$ absorb the time step and gyromagnetic factor. Only the combined coefficients are identified. The velocity kernel is an assumption. Section 3 motivates testing state and input lags too. A scalar self-exchange field always vanishes under the cross product. The example excludes all self-exchange, allows both local and nonlocal damping and uses unrestricted $3\times3$ cross-site blocks so different coordinate frames are possible.

Write $m_{-i,t}$ for all spins other than site $i$. For site $i$ concatenate $w_{it}=(-m_{-i,t},v_t,v_{t-1},\ldots,v_{t-L},-u_t)$ and arrange unknown blocks in $M_i$. With column-major vectorization the design row block is

```math
v_{it}=[m_{it}]_\times M_i w_{it}
=(w_{it}^\top\otimes [m_{it}]_\times)\mathrm{vec}(M_i).
```

Stack these across the trajectory. The script uses equivalent row-major ordering. Each site and step contributes at most two independent equations. Test rank after excluding invisible columns. If the stacked design $\mathcal X_i$ has full column rank, the unregularized solution for the stacked tangent observations $\mathcal V_i$ is

```math
\hat\theta_i=\mathcal X_i^\dagger \mathcal V_i.
```

Small singular values indicate coefficient combinations the trace barely constrains. In the example each site has 87 unknowns from $3(6+9+9+5)$, with three output components, two other spins, current and delayed velocities, and five token features. For large networks, add a group penalty across all interaction blocks of a neighbor, and compare different sparsity levels on validation data. Estimate connections by block norms. A small graph bandwidth or a good fit under a constrained grid is a further requirement for spatial locality. A sparse graph alone need not embed locally in a regular lattice.

For prediction, solve

```math
(I-C_t A)v_t=C_t\left[-Jm_t-Bu_t+\sum_{\ell=1}^L K_\ell v_{t-\ell}\right].
```

This uses only the current state, actual input and past memory. If $A=A^\top\succeq0$, the solve is unique. For any null vector $v=C_tAv$, we have $v^\top Av=(Av)^\top C_t Av=0$ by skew symmetry. Positivity gives $Av=0$, hence $v=0$. Long rollouts can still be unstable if the fitted memory injects energy. The example fits unconstrained coefficients and reports the training design's condition number. Noise affects both sides of the regression, so use forward multi-step refinement and the symmetric positive damping constraint in a real identification experiment.

### 6. Choosing the model

For each candidate, count the spin state, any stored velocities, input history, decoder, token table, and cost of the implicit solve. Among candidates satisfying a fixed held-out error tolerance, choose the cheapest for a specified deployment budget. Test at least a no-memory model, a model with a few memory lags, and a model retaining additional state. Compare against an unconstrained recurrence with the same budget. During free generation the readout must produce $p_t$ before the student samples $a_t$. The original teacher must no longer update the state. Preserving specific internal mechanisms needs further checks on unseen contexts and matched internal interventions.

## Synthetic recovery

The [NumPy example](#reproduction) uses a deliberately favorable teacher with three spins, a one-step velocity memory, two exchange edges, a known input feature table and a 16-token readout. A fixed affine mixing hides nine instantaneous spin components among five irrelevant recurrent coordinates. Each example uses one 3,200-step autoregressive sequence, fitting on the first 2,400. The full current teacher log odds reveal the spin span in the clean case. This example uses only the instantaneous target $f_t$ given by the 15 log odds against the last token. The code estimates the nine-dimensional linear span from those targets, assumes three-dimensional sites, and fits the specified discrete law. The model also stores the previous velocity to advance the dynamics. The test does not establish future-feature selection, nonlinear embedding discovery, transformer transfer or a net compression ratio.

### A worked recovery

In the clean example (seed 42), nine retained coordinates gave 55 polynomial columns. The last three singular values were below $2\times10^{-13}$, while the preceding one was about 29.17. A pair of quadratic forms gave three sets of eigenvalues.

```text
-2.10679154   -2.10679154   -2.10679154
-0.55201477   -0.55201477   -0.55201477
 1.01002624    1.01002624    1.01002624
```

The values depend on which two combinations we choose. Their multiplicities identify the candidate sites. The inferred exchange strengths, measured as the Frobenius norm of each block divided by $\sqrt{3}$, gave this graph up to a site permutation.

```text
site 1  —— 0.075 ——  site 2  —— 0.110 ——  site 3
```

The estimated strength of the missing edge was below $3\times10^{-16}$ in this run. We supplied the equation family and input features. The algorithm inferred which off-diagonal blocks carried a signal.

### Noise and replication

The first exploratory run exposed nearly coincident eigenvalue groups under noise. On seed 42 with noisy measurements, a single candidate $T$ gave a 32-step error of 1.23. Choosing among 64 candidates by separation between adjacent triples relative to spectral range on training data reduced that error to 0.052. Because this selection favors triples by construction, we must also check radii and dynamics on independent data.

The script samples 1,024 candidates for $S$ and chooses a positive definite combination with a favorable eigenvalue ratio. It uses a relative singular cutoff of $10^{-9}$ for the predictive rank and clean polynomial nullspace. The noisy polynomial fit uses the largest adjacent singular-value ratio as a heuristic.

An additional sweep uses seeds 0 to 9, each with a fresh mixing, readout, input map, initial state and token draws, and the same underlying exchange and damping law. The noise test corrupts each observed state channel with independent Gaussian noise at 1% of its training standard deviation. Probabilities and token features stay clean.

| Median over 10 additional runs | Clean | 1% measurement noise |
|---|---:|---:|
| Exchange relative Frobenius error | $4.94\times10^{-15}$ | 1.28% |
| Damping relative Frobenius error | $2.05\times10^{-14}$ | 11.20% |
| Memory relative Frobenius error | $5.66\times10^{-14}$ | 43.19% |
| 32-step RMS endpoint distance with memory | $1.36\times10^{-14}$ | 0.0542 |
| 32-step RMS endpoint distance without memory | 0.0789 | 0.1027 |
| Shared sampled prefix out of 128 | 128 | 29 |

Parameter errors use truth solely for orthogonal frame alignment and scoring. The 32-step check uses 24 held-out windows per trace. Each begins with an observed state and the previous velocity and replays token inputs. Endpoint errors are Euclidean distances to the recovered spins, including measurement noise, aggregated by root mean square across sites and windows. The autonomous check initializes once from the observed boundary and uses the fitted readout, supplied token feature table and identical random draws for paired sampling. Under measurement noise the estimated memory coefficients varied substantially even though including memory improved prediction. A useful predictive fit can leave the underlying parameters uncertain.

## Reproduction

The example is self-contained. It needs Python and NumPy, with no model downloads. We used Python 3.12.14 and NumPy 2.3.5. From `studies/spin-recovery`, run [spin_recovery.py](spin_recovery.py) with the following commands.

```sh
python spin_recovery.py
python spin_recovery.py --sweep
```

The first command runs the clean example and two noisy variants. The second runs ten clean and ten noisy recoveries. Exact eigenvalues, site order and numerical errors can vary with linear algebra libraries because a basis for a repeated eigenspace is not unique. Compare multiplicities, recovered edge strengths and rollout errors.
