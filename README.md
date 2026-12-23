# Lattice Brain

**Can we recover a small network of coupled oscillators from an autoregressive language model by watching it compute?**

We want to learn the interaction laws of the lattice from a trained model. The intended result is a system that reads tokens, updates its own state and generates a continuation after the teacher is disconnected. To call this *circuit transfer*, we would also need evidence that the two systems use corresponding internal mechanisms.

**[A single 550.5 KiB ring replaced all 16 attention heads and the output projection in layer 16 of Qwen3-0.6B](EXPERIMENT_06.md)** at every token. On 2,048 new interior copying queries Qwen improved from 86.13% to 99.71%. Across all known transitions in the same sequences, including random distractors, accuracy rose from 3.38% to 6.16%.

The revised ring uses 22.32 times less storage than that layer’s attention weights and takes longer to run. The rest of Qwen still processes the sequence. These tests cover 128-token inputs drawn from 192 single-token words. The copy gains depend on a task-specific correction learned from labeled examples. General language performance and the existence of oscillator dynamics inside Qwen remain open questions.

## Experiment reports

| Report | Main finding | Offline dashboard |
|---|---|---|
| [01 · Search for oscillator sites](EXPERIMENT_01.md) | None of 1,008 candidates passed validation. A separate intervention isolated four heads that contribute to copying. | [Layers](results/qwen3_01/index.html) · [Heads](results/qwen3_01/heads/index.html) |
| [02 · Four heads, one ring](EXPERIMENT_02.md) | Replacing the four outputs restored most of the lost accuracy. Editing one stored value weakened the original answer but failed to make the alternate win inside Qwen. | [Storage and retrieval](results/qwen3_02/index.html) |
| [03 · Compress the value table](EXPERIMENT_03.md) | Five-bit values reduced the table from 384 to 61.8 KiB. Qwen lost one correct answer on 4,096 additional queries. | [Precision sweep](results/qwen3_03/index.html) |
| [04 · Generate phases on demand](EXPERIMENT_04.md) | A polynomial rule replaced 96 KiB of phases. On a new set of 4,096 queries, Qwen got 2,455 correct versus 2,450 with stored phases. | [Phase diagrams](results/qwen3_04/index.html) |
| [05 · Generate head values](EXPERIMENT_05.md) | A learned Fourier law reduced the value payload from 63,244 to 32,100 bytes and improved copy accuracy from 58.2% to 72.7%. Exact Fourier reconstruction cost 12.4 times the stored values. | [Value generators](results/qwen3_05/index.html) |
| [06 · One ring for a full attention layer](EXPERIMENT_06.md) | Replacing layer 16 attention improved final copy accuracy from 58.69% to 94.14% on 1,024 new queries. The first design lost accuracy across all positions, prompting a revised match rule. | [Layer comparison](results/qwen3_06/index.html) |

Read the linked reports on GitHub. To use the dashboards, [download the repository ZIP](https://github.com/andthattoo/lattice-brain/archive/refs/heads/main.zip) or clone the repository. Open the corresponding `index.html` under `results/` in a browser. Each dashboard embeds its data and runs offline.

### Four-head results on the same 768 queries

Each row uses the original held-out cases from Experiment 02. File sizes include the alphabet, phases or formula descriptor, value table, readout parameters and ring update settings. The running ring state occupies a separate 96 KiB per sequence.

| Configuration | Lattice file | Standalone recall | Qwen correct |
|---|---:|---:|---:|
| Intact Qwen | — | — | 478 |
| Four final-position outputs zeroed | — | — | 103 |
| [FP32 values, stored phases](results/qwen3_02/memory.npz) | 491.8 KiB | 767 | 457 |
| [Five-bit values, stored phases](results/qwen3_03/q5.npz) | 169.6 KiB | 767 | 457 |
| [Five-bit values, generated phases](results/qwen3_04/poly31.npz) | 73.6 KiB | 768 | 459 |
| [Generated phases and values, 48 pairs](results/qwen3_05/controls/lift2_48.npz) | 24.7 KiB | 768 | 472 |
| [Generated phases and values, 80 pairs](results/qwen3_05/task/lift_80.npz) | 43.2 KiB | 768 | 565 |

The [whole-layer comparison](EXPERIMENT_06.md#first-comparison) also tests these 768 queries. The selected and compact models each got 736 right. See [how to install the revised layer](EXPERIMENT_06.md#use-the-saved-replacement) in Qwen.

### Try the four-head memory locally

From the repository root, run this example with Python and NumPy. It stores a successor at position 42, repeats its two-word cue at the end and checks that the retrieved word follows a change to the stored token.

```python
from phase_memory import Memory

memory = Memory.load("results/qwen3_05/task/lift_80.npz")
tokens = memory.alphabet[:128].copy()
tokens[-2:] = tokens[40:42]
for successor in (memory.alphabet[42], memory.alphabet[128]):
    tokens[42] = successor
    word, writes, _ = memory.predict(tokens[None, :])
    assert word[0] == successor
    print(int(word[0]), writes.shape)
```

The example runs on CPU without Qwen. The [GPU setup](EXPERIMENT_01.md#reproduce-locally) and the reproduction sections in each report cover the teacher experiments. We used [Qwen/Qwen3-0.6B at the tested revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). The repository includes the trained lattice files, aggregate scores and tests. The original Qwen checkpoint and local per-token traces stay outside Git. Run `python -m unittest -v` after installing the experiment dependencies.

## Research notes

**Synthetic result.** We recovered three hidden spins, their connections and a one-step memory law from a synthetic autoregressive teacher. The clean experiment checks the inverse equations under favorable assumptions. With 1% measurement noise, the median relative error in the memory coefficients rose to 43%. Whether a pretrained transformer admits this representation remains open.

[Motivation](#from-geometry-to-computation) · [Fourier analogy](#what-would-a-fourier-transform-of-computation-do) · [Spin dynamics](#why-use-spins) · [Extraction](#extracting-the-lattice) · [Results](#synthetic-recovery) · [LLM experiment](#a-first-test-on-a-transformer) · [Reproduction](#reproduction)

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

## A first test on a transformer

The protocol below describes the full research plan. [Experiment 01](EXPERIMENT_01.md) tested copying, recorded traces and screened the geometry of predictive coordinates. No candidate qualified for a spin dynamics fit. [Experiment 02](EXPERIMENT_02.md) tested a designed lattice on the four copying heads and compared paired storage edits. Autonomous generation and complete mechanism transfer remain open.

1. **Establish the teacher behavior.** Generate fresh symbol sequences with a repeated cue, intervening distractors and a known successor. Vary gap length, number of bindings and conflicting cues. Verify that the teacher reliably copies the successor before attributing the operation to a head or group of heads.
2. **Collect the trace.** Record sampled tokens, token probabilities and selected causal activations under a fixed decoding policy. Separate discovery, validation and test sequences by prefix and pairing. Reserve entire gap lengths and symbol combinations for the final test. Begin with ordinary generation. If coverage is poor, replay prefixes with alternate continuations and report those measurements separately.
3. **Fit the predictive basis.** Compare current targets, token-conditioned future targets, and a small set of interaction features. Report retained rank, number of training rows, effective design rank and held-out error.
4. **Try to falsify the spin hypothesis.** Compare quadratic residuals, eigenvalue multiplicities and held-out radius variation across candidate block sizes. Run the entire selection procedure on matched controls. Gaussian features with the same covariance test whether second moments suffice. Shuffling time leaves the geometric constraints intact while destroying predictable dynamics. A known spherical normalization in the teacher is another possible source of constant radii.
5. **Compare complete models.** Fit a direct associative memory, a generic recurrent update and the constrained spin update with and without delayed terms. Compare them at matched storage and compute budgets. Include the cost of the encoder, decoder, initialization, input table and each implicit solve. Measure held-out successor accuracy, probability divergence, internal write error, storage, latency and error growth with gap length.
6. **Disconnect the teacher.** Evaluate both a warm start from an observed state and a cold start from tokens alone. The warm start tests continuation. The cold start also tests whether the lattice can build its own state from the prompt.
7. **Test mechanism transfer.** Replace one stored successor while preserving unrelated bindings, then compare the effect of corresponding internal changes in the teacher and lattice. Include matched changes to unrelated components. Agreement on ordinary sequences is weaker evidence than agreement under these counterfactuals.

### Decision rule

If the geometry does not hold on unseen data, reject this affine spin representation for the measurements tested. If the geometry holds but the dynamics fail, investigate missing state or a different interaction law. If the model predicts well but a simpler memory is cheaper, the efficiency hypothesis remains unsupported. A general claim about LLM circuits requires independent evidence across tasks and models.

## Reproduction

The following example is self-contained. It needs Python and NumPy, with no model downloads. We used Python 3.12.14 and NumPy 2.3.5. Save the Python block as `spin_recovery.py` and run

```sh
python spin_recovery.py
python spin_recovery.py --sweep
```

The first command runs the clean example and two noisy variants. The second runs ten clean and ten noisy recoveries. Exact eigenvalues, site order and numerical errors can vary with linear algebra libraries because a basis for a repeated eigenspace is not unique. Compare multiplicities, recovered edge strengths and rollout errors.

<details>
<summary>Show the NumPy recovery experiment</summary>

```python
"""One synthetic closed-loop trajectory. No LLM required. Python + NumPy.
Tests a sufficient case: logits reveal the retained linear span, recorded
states are noiseless affine mixtures, and the teacher follows our discrete
Gilbert law. The extraction functions do not receive the teacher weights.
Run with python spin_recovery.py for the worked example. Append --sweep for
ten additional runs with independently sampled parameters, tokens and noise.
Each recovery uses a single autoregressive sequence. The vocabulary features
are given. The three vector components per site and equation family are
assumptions. Only training data are used to choose the coordinate system.
"""
import numpy as np

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def cross_matrix(m):
    # C w is the cross product m x w, separately for each site.
    n = len(m)
    c = np.zeros((3*n, 3*n))
    for i, (x, y, z) in enumerate(m):
        c[3*i:3*i+3, 3*i:3*i+3] = [[0,-z,y],[z,0,-x],[-y,x,0]]
    return c

def step(m, u, last_v, law):
    J, A, K, B = law
    c = cross_matrix(m)
    rhs = c @ (-J @ m.ravel() - B @ u + K @ last_v.ravel())
    v = np.linalg.solve(np.eye(m.size) - c @ A, rhs).reshape(m.shape)
    q = (v*v).sum(-1, keepdims=True)/4
    return ((1-q)*m + v)/(1+q), v

def softmax(x):
    p = np.exp(x - x.max(axis=-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)

def simulate(nsteps=3200,seed=42):
    rng = np.random.default_rng(seed)
    n, vocab, width = 3, 16, 5
    J = np.kron([[0,.075,0],[.075,0,.11],[0,.11,0]], np.eye(3))
    L = np.array([[1,-1,0],[-1,2,-1],[0,-1,1.]])
    A = np.kron(.095*np.eye(n)+.021*L, np.eye(3))
    K = np.kron(np.diag([.016,.028,.021]), np.eye(3))
    B = .126*rng.normal(size=(3*n,width))
    law = J,A,K,B
    emb = rng.normal(size=(vocab,width))
    W = .36*rng.normal(size=(vocab,3*n))
    m, v = unit(rng.normal(size=(n,3))), np.zeros((n,3))
    nuisance = np.zeros(width)
    mixing = np.linalg.qr(rng.normal(size=(14,14)))[0] @ np.diag(np.linspace(.7,1.8,14))
    offset = rng.normal(size=14)
    rows = []
    # Store only for paired evaluation of fresh predictions with shared draws.
    draws = rng.random(nsteps)
    for _ in range(nsteps):
        p = softmax(W @ m.ravel())
        a = np.searchsorted(np.cumsum(p),draws[len(rows)])
        u = emb[a]
        x = mixing @ np.r_[m.ravel(),nuisance] + offset
        rows.append((x,p,u,m))
        m, v = step(m,u,v,law)
        nuisance = .73*nuisance + .94*u
    return [np.stack(s) for s in zip(*rows)],law,emb,draws

def select_coordinates(x,p,train):
    # Zero-horizon case. Log odds expose the 9-dimensional spin span here.
    X = x-x[:train].mean(axis=0)
    y = np.log(p[:train,:-1]/p[:train,-1:])
    y -= y.mean(axis=0)
    C = X[:train].T @ X[:train]/train
    e,U = np.linalg.eigh(C)
    Z = X @ (U / np.sqrt(e))
    Q,s,_ = np.linalg.svd(Z[:train].T @ y/train,full_matrices=False)
    r = np.sum(s>s[0]*1.e-9)
    return Z @ Q[:,:r],s

def unmix(z,train,approximate=False,pencils=64):
    # Nullspace of all degree <= 2 polynomial features, including affine terms.
    rng = np.random.default_rng(69)
    t = z[:train]
    d = t.shape[1]
    i,j = np.triu_indices(d)
    f = np.column_stack([t[:,i]*t[:,j],t,np.ones(train)])
    _,s,Vh = np.linalg.svd(f, full_matrices=False)
    # An exploratory singular gap heuristic only for the noise stress test.
    if approximate:
        split = 1+np.argmax(s[:-1]/s[1:])
        null = Vh[split:]
    else:
        null = Vh[s<s[0]*1.e-9]
    n = len(null)
    if n*3!=d or n==0:
        raise ValueError("No exact full spin decomposition for this test")
    H = np.zeros((n,d,d))
    H[:,i,j] = null[:,:len(i)]/2
    H += H.transpose(0,2,1).copy()
    ell = null[:,len(i):-1]
    # Pick a positive definite combination by search (small toy only).
    co = rng.normal(size=(1024,n))
    combo = np.einsum("ni,ijk->njk",co,H)
    eig = np.linalg.eigvalsh(combo)
    score = eig[:,0]/np.maximum(abs(eig[:,0]),abs(eig[:,-1]))
    idx = score.argmax()
    assert score[idx]>1.e-5
    S = combo[idx]
    center = -.5*np.linalg.solve(S,co[idx] @ ell)
    w,P = np.linalg.eigh(S)
    R = (P/np.sqrt(w))@P.T
    # Near-coincident eigenvalue triples make a single random T fragile.
    # Choose T by training spectral separation alone, never using truth.
    best = -np.inf
    for _ in range(pencils):
        T = np.einsum("i,ijk->jk",rng.normal(size=n),H)
        values,vectors = np.linalg.eigh(R@T@R)
        groups = values.reshape(-1,3)
        between = (groups[1:,0]-groups[:-1,-1]).min() if n>1 else 1.
        score = between / (np.ptp(values)+1.e-14)
        if score>best:
            best,lam,U = score,values,vectors
    # Transformed spin observations, up to scale, orientation, permutation.
    spins = ((z-center)@S@R@U).reshape(len(z),n,3)
    radii = np.linalg.norm(spins[:train],axis=-1)
    return spins/radii.mean(axis=0)[None,:,None], lam, s, radii.std(axis=0)

def velocity(m):
    c = np.sum(m[1:]*m[:-1],axis=2,keepdims=True)
    if np.min(c)<-1+1.e-9:
        raise ValueError("Antipodal step")
    return 2*(m[1:]-c*m[:-1])/(1+c)

def fit(m,u,train,lag=True):
    n = m.shape[1]
    d = 3*n
    v = velocity(m[:train]).reshape(train-1,d)
    J,A,K = np.zeros((3,d,d))
    B = np.zeros((d,u.shape[1]))
    rms, cond = [],[]
    for i in range(n):
        sl = slice(3*i,3*i+3)
        idx = np.delete(np.arange(d),np.arange(3*i,3*i+3))
        # No self field. Current damping and delayed velocity are separate.
        feats = [-m[1:train-1].reshape(train-2,d)[:,idx],v[1:]]
        if lag:
            feats.append(v[:-1])
        feats.append(-u[1:train-1])
        x = np.column_stack(feats)
        C = np.cross(m[1:train-1,i,None,:],np.eye(3)).transpose(0,2,1)
        D = (C[:,:,:,None]*x[:,None,None,:]).reshape(-1,3*x.shape[1])
        y = v[1:,sl].ravel()
        theta,_,rank,s = np.linalg.lstsq(D,y,rcond=None)
        if rank!=D.shape[1]:
            raise ValueError("Insufficient independent observations")
        rms.append(np.mean((D@theta-y)**2)**.5)
        cond.append(s[0]/s[-1])
        coef = theta.reshape(3,-1)
        J[sl,idx] = coef[:,:d-3]
        A[sl] = coef[:,d-3:2*d-3]
        if lag:
            K[sl] = coef[:,2*d-3:3*d-3]
        B[sl] = coef[:,-u.shape[1]:]
    return (J,A,K,B),max(rms),max(cond)

def evaluate(m,u,train,law,steps=32):
    # Initial state at each block comes from observations. Token inputs are
    # replayed. Between block starts there is no teacher state correction.
    vs = velocity(m)
    errors = []
    for t in range(train,len(m)-steps,steps):
        mt,vt = m[t],vs[t-1]
        for j in range(steps):
            mt,vt = step(mt,u[t+j],vt,law)
        errors.append(np.linalg.norm(mt-m[t+steps],axis=1))
    return np.sqrt(np.mean(np.square(errors))),len(errors)

def generate(m,p,emb,draws,train,law,steps=128):
    logodds = np.log(p[:train,:-1]/p[:train,-1:])
    W = np.linalg.lstsq(np.c_[m[:train].reshape(train,-1),np.ones(train)],logodds,rcond=None)[0]
    mt,vt = m[train],velocity(m[train-1:train+1])[0]
    predictions = []
    for r in draws[train:train+steps]:
        prob = softmax(np.r_[np.r_[mt.ravel(),1.] @ W,0.])
        a = np.searchsorted(np.cumsum(prob),r)
        predictions.append(prob)
        mt,vt = step(mt,emb[a],vt,law)
    def samples(probs):
        return (np.cumsum(probs,axis=1)<draws[train:train+steps,None]).sum(axis=1)
    ref = p[train:train+steps]
    same = samples(ref)==samples(predictions)
    return int(np.cumprod(same).sum()),float(np.mean(np.abs(ref-np.array(predictions)).sum(axis=1)/2))

def main(noise=0.,pencils=64,seed=42):
    (x,p,u,truth),true_law,emb,draws = simulate(seed=seed)
    train=2400
    print("Noise relative to each channel:",noise,"candidate pencils:",pencils)
    x += noise*x[:train].std(axis=0)*np.random.default_rng(66+seed).normal(size=x.shape)
    z,s = select_coordinates(x,p,train)
    print("Observed dimensions:",x.shape[1],"retained:",z.shape[1])
    m,lam,sv,rdev = unmix(z,train,approximate=noise>0,pencils=pencils)
    m = unit(m)
    n = m.shape[1]
    print("Candidate spin count:",n,"last singular values:",sv[-n-1:])
    print("Generalized eigenvalues:",lam)
    print("Max training std of recovered radii:",max(rdev))
    # A left-handed site frame flips the sign of its scalar self-damping.
    # Choose the handedness consistent with positive local damping.
    pre,_,_ = fit(m,u,train)
    signs = np.sign(np.diag(pre[1]).reshape(n,3).sum(1))
    m *= signs[None,:,None]
    law,rms,cond = fit(m,u,train)
    no_lag,_,_ = fit(m,u,train,False)
    print("Max training residual RMS and design condition:",rms,cond)
    with_lag = evaluate(m,u,train,law)
    without_lag = evaluate(m,u,train,no_lag)
    autonomous = generate(m,p,emb,draws,train,law)
    print("32-step RMS site error and block count, with delay:",float(with_lag[0]),with_lag[1])
    print("32-step RMS site error and block count, no delay:",float(without_lag[0]),without_lag[1])
    print("Autonomous rollout with shared draws (common prefix out of 128, mean TV along paths):",autonomous)
    print("Recovered exchange strengths (block Frobenius norm/sqrt(3)):")
    print(np.linalg.norm(law[0].reshape(n,3,n,3),axis=(1,3))/np.sqrt(3))
    # Only for evaluation. Estimate the coordinate gauge on the training set
    # so the generating and recovered coefficients can be compared.
    P,_,Vh = np.linalg.svd(m[:train].reshape(train,-1).T @ truth[:train].reshape(train,-1))
    O = P @ Vh
    errors = [np.linalg.norm(est-(O@raw if i==3 else O@raw@O.T))/np.linalg.norm(raw)
              for i,(est,raw) in enumerate(zip(law,true_law))]
    print("Relative parameter errors after frame alignment (J, A, K, B):",np.array(errors))
    if noise==0:
        assert max(errors)<1.e-7 and with_lag[0]<1.e-7 and autonomous[0]==128
    return [*errors, with_lag[0], without_lag[0], *autonomous]

def sweep():
    import contextlib, io
    print("Each row: seed, relative errors J A K B, 32-step RMS with / without lag, shared prefix, mean TV")
    for noise in (0.,.01):
        print("Noise:",noise)
        runs = []
        for seed in range(10):
            with contextlib.redirect_stdout(io.StringIO()):
                row = main(noise=noise,seed=seed)
            runs.append(row)
            print(seed, " ".join(f"{e:.5g}" for e in row))
        print("Medians:",np.median(runs,axis=0))

if __name__=="__main__":
    import sys
    if "--sweep" in sys.argv:
        sweep()
    else:
        main()
        main(noise=.01,pencils=1)
        main(noise=.01)
```

</details>
