# Translating a Stan model to Turing.jl

> The examples below come from the Statistical Rethinking translation ([StatisticalRethinkingTuringPluto](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingTuringPluto.jl)); the same rules apply to the Bayesian Workflow models. `notebooks/BW/00-Getting started.jl` shows one Bayesian Workflow model translated.

A Stan program becomes one `@model` function:

| Stan | Turing |
|------|--------|
| `data { ... }` | the arguments of the `@model` function, e.g. `@model function m4_1(height)` |
| `parameters { ... }` | the left-hand sides of `~` statements that are not arguments |
| constraints (`<lower=0>`, `simplex`, …) | the support of the prior distribution (see below) |
| `model { ... }` | the body of the function |
| `transformed parameters` / `generated quantities` | plain Julia on the draws in `posterior_df(chn)` |
| `generated quantities { vector[N] log_lik; ... }` | `pointwise_loglik(model, chn)`: one column per observation `~` statement |

Turing transforms each parameter to the unconstrained scale from the support of
its prior and adds the log Jacobian, so the model is written on the constrained
scale, exactly as in Stan.

```julia
@model function m4_1(height)
    mu ~ Normal(178, 20)
    sigma ~ Uniform(0, 50)
    for i in eachindex(height)
        height[i] ~ Normal(mu, sigma)
    end
end

chn = turing_sample(m4_1(adults.height))
post = posterior_df(chn)
```

## Layout of a notebook

Each Stan model of the CmdStan notebook is shown as Stan code in a markdown
cell, directly followed by the cell with its Turing model. The Stan programs
themselves are run at the end of the notebook with `compare_with_stan`, to
compare the posteriors. These cells only run when `compare_stan` is `true` (the
environment variable `BWP_STAN=true`, or set it in its cell); only then is
CmdStan.jl loaded (`using CmdStan`), which also loads the support package's
CmdStanExt extension with `compare_with_stan` and the other Stan functions.
CmdStan.jl is not a dependency of this project: add it to your default
environment to run them. The notebook ends with `stan_timing`, the elapsed times
of both runs:

* `turing_s`: the Turing run, 4 chains one after another. The first run of a
  model includes Julia's compilation of its code.
* `stan_s`: the CmdStan run, 4 chains in parallel (threads).
* `stan_chains_s`: Stan's own time of the 4 chains, summed; the number to
  compare with `turing_s`.
* `stan_compile_s`: compiling the Stan program; close to 0 when CmdStan.jl
  reuses an executable it built before.

## Sampling

`turing_sample(model)` runs NUTS with Stan's defaults: 4 chains of 1000 draws
after 1000 warmup steps, target acceptance rate 0.8 (Turing's own default is
0.65). Stan's `Sample(delta = 0.99)` is `turing_sample(model; sampler = NUTS(1000, 0.99))`.
Pass `rng = Xoshiro(1)` for reproducible draws and `init = (a = 0.0, …)` for
Stan's `init`.

Models with hundreds of parameters sample much faster with reverse mode
automatic differentiation:
`sampler = NUTS(1000, 0.8; adtype = AutoReverseDiff(; compile = true))`. A
compiled tape is only valid when the model has no `if`s whose branch depends on
the parameter values. Up to about 50 parameters the default, ForwardDiff, is the
better choice.

Other settings used in the notebooks:

| Stan | Turing |
|------|--------|
| initial values uniform on (-2, 2) (Stan's default) | `init = InitFromUniform(-2.0, 2.0)` (Turing's default is a draw from the prior) |
| `save_warmup = true` | `discard_adapt = false`; `ndraws` then includes the warmup iterations |
| `metric = dense_e` | `sampler = NUTS(1000, 0.8; metricT = Turing.Inference.AHMC.DenseEuclideanMetric)` |

For a few models the gradient of an expensive log likelihood is written by hand
and given to ReverseDiff as a rule (`ReverseDiff.@grad`): the Gaussian process
of 11.09, the exam model of 14.07, the varying intercepts of 26.04, the birthday
models of chapter 27 and the multilevel models of 29.02 and 29.03. Each was
checked against automatic differentiation.

## Statements

| Stan | Turing |
|------|--------|
| `x ~ normal(m, s);` (scalar) | `x ~ Normal(m, s)` |
| `y ~ normal(mu, sigma);` (vector `y`) | `for i in eachindex(y); y[i] ~ Normal(mu[i], sigma); end` |
| `b ~ normal(0, 1);` (vector `b` parameter) | `b ~ filldist(Normal(0, 1), K)` |
| `target += f;` | `@addlogprob! f` |
| `y ~ bernoulli_logit(eta);` | `y[i] ~ BernoulliLogit(eta[i])` |
| `y ~ binomial_logit(n, eta);` | `y[i] ~ BinomialLogit(n[i], eta[i])` |
| `y ~ poisson_log(eta);` | `y[i] ~ LogPoisson(eta[i])` |
| `y ~ categorical_logit(s);` | `y[i] ~ Distributions.Categorical(softmax(s))` (CairoMakie also exports a `Categorical`) |
| `y ~ ordered_logistic(eta, c);` | `y[i] ~ OrderedLogistic(eta[i], c)` |
| `y ~ neg_binomial_2_log(eta, phi);` | `y[i] ~ NegativeBinomial(phi, logistic(log(phi) - eta[i]); check_args = false)`, or `@addlogprob! neg_binomial_2_log_lpmf(y[i], eta[i], phi)` (`check_args = false`: during warmup the probability can round to 0) |

Write the likelihood of observed data as a loop over the observations, one `~`
per observation. `pointwise_loglik(model, chn)` then has one column per
observation, which PSIS and WAIC need. A single `y ~ MvNormal(mu, sigma^2 * I)`
is faster, but has one column for all observations together.

When a probability parameter is passed to a distribution directly, as in
`k ~ Binomial(n, p)`, NUTS can round `p` to exactly 0 or 1 during warmup. Use
the logit forms above where the model has a linear predictor, or switch the
check off: `Binomial(n, p; check_args = false)`, `Bernoulli(p; check_args = false)`.

Stan's normal is parameterised by sd, like Distributions.jl's. Stan's
`exponential(rate)` is `Exponential(1 / rate)`, and `cauchy`/`student_t` map to
`Cauchy` and `LocationScale(m, s, TDist(nu))`.

Mixtures: Stan's `target += log_mix(theta, lp1, lp2)` is
`y[n] ~ MixtureModel([LogPoisson(mu1), LogPoisson(mu2)], Categorical([theta, 1 - theta]; check_args = false))`,
which keeps one column per observation for `pointwise_loglik`. CairoMakie also
exports a `Categorical`, so import the one of Distributions:
`using BayesianWorkflowTuringPlutoSupport.Turing.Distributions: Categorical`.
In the same way `using Optim` makes `Flat` ambiguous; write `import Optim`.

## Constraints

Turing has no constraints of its own: the support of the prior is the
constraint.

| Stan | Turing |
|------|--------|
| `real x; x ~ normal(m, s);` | `x ~ Normal(m, s)` |
| `real<lower=0> x; x ~ exponential(1);` | `x ~ Exponential(1)` |
| `real<lower=a, upper=b> x; x ~ uniform(a, b);` | `x ~ Uniform(a, b)` |
| `real<lower=0> x; x ~ normal(0, 1);` | `x ~ truncated(Normal(0, 1); lower = 0)` |
| `vector<lower=0>[K] s; s ~ exponential(1);` | `s ~ filldist(Exponential(1), K)` |
| `simplex[K] p; p ~ dirichlet(alpha);` | `p ~ Dirichlet(alpha)` |
| `cholesky_factor_corr[K] L; L ~ lkj_corr_cholesky(eta);` | `L ~ LKJCholesky(K, eta)` (`L.L` is the lower triangular factor) |
| `ordered[K] c; c ~ normal(0, s);` | `c ~ ordered(filldist(Normal(0, s), K))` |

`truncated(Normal(0, 1); lower = 0)` differs from Stan's half-normal only by a
constant (`log 2`), which does not change the posterior. That holds only when
the parameters of the truncated distribution are fixed numbers. With
parameters of the model in it, `truncated` divides by a probability that
depends on them, and Stan's unnormalized statement is a flat prior with an
`@addlogprob!`:

| Stan | Turing |
|------|--------|
| `real x;` without a prior | `x ~ Flat()` |
| `real<lower=a> x;` without a prior | `x ~ FlatPos(a)` |
| `vector<lower=U>[N] y_cens; y_cens ~ normal(mu, sigma);` | `y_cens ~ filldist(FlatPos(U), N)` and `@addlogprob! loglikelihood(Normal(mu, sigma), y_cens)` |
| `positive_ordered[2] s;` without a prior | `s1 ~ FlatPos(0); d ~ FlatPos(0); s = [s1, s1 + d]` |
| a second `~` statement for the same parameter | `@addlogprob! logpdf(...)` |
| `vector<offset=mu, multiplier=sigma>[K] a; a ~ normal(mu, sigma);` | `a_raw ~ filldist(Normal(0, 1), K)` and `a = mu .+ sigma .* a_raw`; `add_affine!` adds `a` to the draws |
| `lkj_corr(eta)` on `corr_matrix[K] Omega` | `L ~ LKJCholesky(K, eta)`, `Omega = L.L * L.L'` |

With flat priors and an improper posterior, CmdStan may stop with an error.
Turing does not: the chains run away to huge values and every transition is
divergent, so check `sampler_summary` and R-hat (see chapters 4 and 5.6).

## Names

Turing names the elements of a vector parameter `b[1]`, `b[2]`, …;
`posterior_df(chn)` renames them as CmdStan.jl does, `b.1`, `b.2`, … (a matrix
element `S[1, 2]` becomes `S.1.2`, and the factor of an `LKJCholesky`
parameter, `L.L[2, 1]`, becomes `L.2.1`), so the code that works on the draws
is the same as in the CmdStan notebooks.

## Index variables

Stan's `vector[k] a;` with `mu[i] = a[clade_id[i]]` becomes
`a ~ filldist(Normal(0, 0.5), k)` and `a[clade_id[i]]` in the model. The draws
are named `a.1`, `a.2`, …, as in Stan's `posterior_df`.

## Families of models

Every model is written out in the notebook as an `@model`, directly below the
Stan model it translates, with the same names for the data and the parameters.
When several Stan models of a notebook differ only in their data or the numbers
in their priors, one `@model` can serve them all, with those as arguments; see
`logit_prior` in the notebook of chapter 4.

## Quadratic approximation

CmdStan.jl's `quap(model; data, init)` becomes `turing_quap(model; init)`. The
mode is Turing's `maximum_a_posteriori`, the mode of the posterior of the
parameters themselves (no Jacobian), as in rethinking's `quap()`; the
covariance is the inverse negative Hessian there. CmdStan.jl's `quap`
estimates the covariance from Laplace draws, so its sds differ a little.

## Model comparison (PSIS, WAIC)

A Stan program for `compare_models` computes `log_lik` in `generated quantities`.
With Turing, `pointwise_loglik(model, chn)` re-evaluates the model for every
draw and returns the draws × observations matrix that `compare_models`,
`psisloo` and `waic` take in place of a Stan fit:

```julia
ll11_9 = pointwise_loglik(m11_9(d.T, d.cid), chn11_9)
compare_models("m11.9" => ll11_9, "m11.10" => ll11_10; criterion = :PSIS)
```

For a quadratic approximation (rethinking's `WAIC` and `PSIS` of a `quap` fit),
`pointwise_loglik(model, q; rng)` evaluates the model for 4000 draws of the
`turing_quap` result `q`.

## Diagnostics and SBC

The convergence diagnostics of the support package (`rhat`, `ess_bulk`,
`ess_tail`, `mcse_mean`, `draws_summary`, …) take an iterations × chains
matrix: `draws_matrix(chn, "b.1")` for a Turing result (CmdStan.jl:
`draws_matrix(fit, "b.1")`). `turing_summary(chn)` gives the bulk ESS and R̂ of
every parameter at once.

Simulation-based calibration: CmdStan.jl's `sbc_run` becomes `turing_sbc_run`,
with the same arguments, except that the `StanModel` is replaced by a function
that builds the Turing model for a simulated dataset,
`data -> bio_sbc(data.y, …)`. It returns the same table, with the same generators
and seeds, so the simulated datasets are those of the CmdStan notebooks. The rank
and uniformity functions (`sbc_rank`, `sbc_gamma`, `sbc_ecdf_band`, `sbc_plot`)
work on ranks from any sampler.
