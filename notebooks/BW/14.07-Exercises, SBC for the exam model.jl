### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 2cb86761-2435-5e67-b373-22aef0a7714f
using Pkg

# ╔═╡ 6efc6cc6-2ade-5e0e-8a7f-58a593afed12
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ df7299ea-0d83-5fb1-82c3-bad5f393ce71
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflowTuringPlutoSupport
end

# ╔═╡ 6b5c9c63-abcf-5580-b955-7a96bf800f88
md" ## Chapter 14.4 - Simulation-based calibration checking: exercise 14.5, the exam model."

# ╔═╡ 4ed1483e-c526-5386-b9fe-1d9d3f495dd0
md" ##### Set page layout for notebook."

# ╔═╡ baad7ccc-b802-5198-b653-e069f255908d
notebook_layout()

# ╔═╡ 912da936-0e19-5883-9503-5b41b62b0e67
md"""
Exercise 14.5: SBC for the item-response model with guessing and discrimination parameters of Sections 4.3 and 4.4 (``J = 32`` students, ``K = 24`` items), with the Stan program of the chapter 4 notebook and its Turing translation.

The CmdStan notebook fits each simulated dataset with CmdStan through `sbc_run` of BayesianWorkflowCmdStanPlutoSupport. Here `turing_sbc_run` of the support package does the same with Turing.jl: it takes the same arguments as `sbc_run`, except that the `StanModel` is replaced by a function that builds the Turing model for a dataset, and it returns the same table. The simulated exams are the same as in the CmdStan notebook (same generator, same seeds). The fits run one after another (the CmdStan notebook runs 5 at a time); to keep the running time down, each fit uses 2 chains of 500 draws (the same 1000 draws, thinned to 99, as Stan's 4 chains of 250) after a warmup of 500 iterations (against Stan's 1000), and the gradient of the log likelihood is written out by hand (see below). The Stan program is run once, for one representative simulated exam, in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""


# ╔═╡ 1de4fd00-dadd-55ea-885d-1a4b2c7181f4
M = 99;

# ╔═╡ 72e7ce71-e24a-538c-bf09-62552389e1f8
md"""
Stan's `vector<offset=mu, multiplier=sigma>[K] a` samples ``a`` on the unconstrained scale ``a^{\text{raw}} = (a - \mu)/\sigma``. The Turing model does the same explicitly, as in the 04 notebook: it samples `alpha_raw`, `beta_raw` and `gamma_raw` with normal(0, 1) priors, and `add_affine!` adds ``\alpha``, ``\beta`` and ``\gamma`` to the draws, with Stan's names `alpha.1`, `beta.1`, ….
"""


# ╔═╡ ce1d32fe-b0a0-5936-b09f-6abf18b27bdc
md"""###### The Stan program of the CmdStan notebook (`stan_irt`):
```stan
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta, mu_sigma_gamma;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta, sigma_gamma;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
  vector<offset=1, multiplier=sigma_gamma>[K] gamma;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  gamma ~ normal(1, sigma_gamma);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  sigma_gamma ~ exponential(1/mu_sigma_gamma);
  y ~ bernoulli(0.25 + 0.75*inv_logit(gamma[item] .* (alpha[student] - beta[item])));
}
```
###### The Turing translation of the 04 notebook, with a second method of `irt` to build it for a simulated exam and `irt_draws!` to add ``\alpha``, ``\beta`` and ``\gamma`` to the draws. Stan's `exponential(1/mu)` (a rate) is `Exponential(mu)` (a scale). The log likelihood is in the function `irt_loglik`, so that its gradient can be written out by hand below. The model has 84 parameters and 768 observations; it is sampled with ReverseDiff, starting at `alpha_raw = beta_raw = gamma_raw = 0` and all scales 1 (Stan's `init = 0.1` starts near the same point)."""

# ╔═╡ a8c3a210-33bf-5dc3-a708-894266b31e9e
begin
	J, K = 32, 24
	irt_loglik(α, β, γ, student, item, y) =
		sum(guessing_lpmf(y[n], γ[item[n]] * (α[student[n]] - β[item[n]])) for n in eachindex(y))
	# h: the hyperpriors; alpha, beta and gamma are added to the draws by `irt_draws!`
	@model function irt(student, item, y, h)
		mu_beta ~ Normal(h.mu_mu_beta, h.sigma_mu_beta)
		sigma_alpha ~ Exponential(h.mu_sigma_alpha)
		sigma_beta ~ Exponential(h.mu_sigma_beta)
		sigma_gamma ~ Exponential(h.mu_sigma_gamma)
		alpha_raw ~ filldist(Normal(0, 1), J)
		beta_raw ~ filldist(Normal(0, 1), K)
		gamma_raw ~ filldist(Normal(0, 1), K)
		alpha = sigma_alpha .* alpha_raw
		beta = mu_beta .+ sigma_beta .* beta_raw
		gamma = 1 .+ sigma_gamma .* gamma_raw
		@addlogprob! irt_loglik(alpha, beta, gamma, student, item, y)
	end
	irt(d::NamedTuple) = irt(d.student, d.item, d.y, (; d.mu_mu_beta, d.sigma_mu_beta, d.mu_sigma_alpha, d.mu_sigma_beta, d.mu_sigma_gamma))
	init_irt = (mu_beta = 0.0, sigma_alpha = 1.0, sigma_beta = 1.0, sigma_gamma = 1.0,
		alpha_raw = zeros(J), beta_raw = zeros(K), gamma_raw = zeros(K))
	function irt_draws!(post)
		add_affine!(post, "alpha", "alpha_raw", J; multiplier = "sigma_alpha")
		add_affine!(post, "beta", "beta_raw", K; offset = "mu_beta", multiplier = "sigma_beta")
		add_affine!(post, "gamma", "gamma_raw", K; offset = 1.0, multiplier = "sigma_gamma")
	end
end;


# ╔═╡ 178e8eab-7922-56ae-8882-ec60d08ab563
md"""
The SBC runs 200 fits of this model, many of them to posteriors with funnels that need long NUTS trajectories, so the gradient should be cheap. ReverseDiff differentiates the loop over the 768 answers in `irt_loglik` operation by operation. The next cell gives it a rule for this function: the derivative of the log likelihood with respect to ``\alpha``, ``\beta`` and ``\gamma``, in one pass over the answers. The priors, the transformations and ``\alpha = \sigma_\alpha \alpha^{\text{raw}}`` etc. are still differentiated automatically, and the model does not change. The rule is checked against ForwardDiff (which does not use it) below, after the generator.
"""


# ╔═╡ eeba460b-c745-551d-81f2-0d1575045acd
# the model-specific hand-written gradient of `irt_loglik`
begin
	using BayesianWorkflowTuringPlutoSupport: ReverseDiff
	using BayesianWorkflowTuringPlutoSupport.ReverseDiff: TrackedArray
	function irt_loglik_grad(α, β, γ, student, item, y)
		gα, gβ, gγ = zeros(length(α)), zeros(length(β)), zeros(length(γ))
		for n in eachindex(y)
			j, k = student[n], item[n]
			d = α[j] - β[k]
			p = logistic(γ[k] * d)
			g = y[n] == 1 ? 0.75 * p * (1 - p) / (0.25 + 0.75 * p) : -p      # d loglik / d η
			gα[j] += g * γ[k]
			gβ[k] -= g * γ[k]
			gγ[k] += g * d
		end
		gα, gβ, gγ
	end
	irt_loglik(α::TrackedArray, β::TrackedArray, γ::TrackedArray, student, item, y) =
		ReverseDiff.track(irt_loglik, α, β, γ, student, item, y)
	BayesianWorkflowTuringPlutoSupport.ReverseDiff.@grad function irt_loglik(α, β, γ, student, item, y)
		# read the current values in both passes: a compiled tape is used for every draw
		vals() = ReverseDiff.value.((α, β, γ))
		back(Δ) = (map(g -> Δ * g, irt_loglik_grad(vals()..., student, item, y))..., nothing, nothing, nothing)
		irt_loglik(vals()..., student, item, y), back
	end
	irt_nuts(warmup) = NUTS(warmup, 0.8; adtype = AutoReverseDiff(; compile = true))
end;


# ╔═╡ 30f0df42-90c5-5784-bd5a-abe08804aab6
md"
The generator draws all hyperparameters from their priors, then the abilities, difficulties and discriminations, then the ``32 \times 24`` answers. With the hyperpriors of the chapter (exponential with mean 5 for ``\sigma_\alpha`` and ``\sigma_\beta``, mean 0.5 for ``\sigma_\gamma``, ``\mu_\beta \sim \text{normal}(0, 5)``) some simulated exams are extreme: about 4% have more than 95% correct answers and 4% fewer than 30% (nothing but guessing). Section 4.4 avoided this by fixing the hyperparameters. Here both are tried: the chapter's hyperpriors, and tighter ones (``\mu_\beta \sim \text{normal}(0, 1)``, means 1 for ``\sigma_\alpha``, ``\sigma_\beta``).
"

# ╔═╡ 167f5083-121c-5f0e-9861-6b6d11704640
begin
	function gen_irt(rng, hp)
		μβ = hp.mu_mu_beta + hp.sigma_mu_beta * randn(rng)
		σα, σβ, σγ = hp.mu_sigma_alpha * randexp(rng), hp.mu_sigma_beta * randexp(rng), hp.mu_sigma_gamma * randexp(rng)
		α, β, γ = σα .* randn(rng, J), μβ .+ σβ .* randn(rng, K), 1 .+ σγ .* randn(rng, K)
		student, item = repeat(1:J; inner = K), repeat(1:K; outer = J)
		y = Int.(rand(rng, J * K) .< 0.25 .+ 0.75 .* logistic.(γ[item] .* (α[student] .- β[item])))
		truth = (mu_beta = μβ, sigma_alpha = σα, sigma_beta = σβ, sigma_gamma = σγ, var"alpha.1" = α[1], var"beta.1" = β[1], var"gamma.1" = γ[1])
		(truth, merge((N = J * K, J = J, K = K, student = student, item = item, y = y), hp))
	end
	hp_chapter = (mu_mu_beta = 0.0, sigma_mu_beta = 5.0, mu_sigma_alpha = 5.0, mu_sigma_beta = 5.0, mu_sigma_gamma = 0.5)
	hp_tight = (mu_mu_beta = 0.0, sigma_mu_beta = 1.0, mu_sigma_alpha = 1.0, mu_sigma_beta = 1.0, mu_sigma_gamma = 0.5)
	let rng = Xoshiro(150)
		DataFrame(map([("chapter hyperpriors", hp_chapter), ("tighter hyperpriors", hp_tight)]) do (label, hp)
			fc = [mean(gen_irt(rng, hp)[2].y) for _ in 1:2000]
			(hyperpriors = label, exams_over_95pct_correct = mean(fc .> 0.95), exams_under_30pct_correct = mean(fc .< 0.3))
		end)
	end
end

# ╔═╡ f0ade142-66c5-585b-9247-b30d6c73e4e1
md" ###### The gradient with the hand-written rule against ForwardDiff, for a simulated exam at three random points (largest differences of the log density and of the gradient), and the time per gradient in μs:"


# ╔═╡ 3fc979a5-9c80-5099-9493-3fc4beb60b27
let
	DP = Turing.DynamicPPL
	m = irt(gen_irt(Xoshiro(1), hp_chapter)[2])
	ℓ(adtype) = DP.LogDensityFunction(m, DP.getlogjoint_internal, DP.LinkAll(); adtype)
	lg = DP.LogDensityProblems.logdensity_and_gradient
	ℓ_fd, ℓ_hand = ℓ(AutoForwardDiff()), ℓ(AutoReverseDiff(; compile = true))
	diffs = map(1:3) do i
		x = 0.7 .* randn(Xoshiro(i), 4 + J + 2K)
		(lp_fd, g_fd), (lp_hand, g_hand) = lg(ℓ_fd, x), lg(ℓ_hand, x)
		(abs(lp_fd - lp_hand), maximum(abs, g_fd .- g_hand))
	end
	μs(ℓ) = (x = 0.7 .* randn(Xoshiro(1), 4 + J + 2K); lg(ℓ, x); 1e4 * @elapsed for _ in 1:100; lg(ℓ, x); end)
	(max_diff_logdensity = maximum(first, diffs), max_diff_gradient = maximum(last, diffs), μs_forwarddiff = μs(ℓ_fd), μs_hand = μs(ℓ_hand))
end


# ╔═╡ afb44a56-4100-5dae-98c1-025f5602bf6a
begin
	irt_vars = ["mu_beta", "sigma_alpha", "sigma_beta", "sigma_gamma", "alpha.1", "beta.1", "gamma.1"]
	t_sbc_irt = @elapsed sbc_irt = reduce(vcat, [DataFrames.transform(turing_sbc_run(irt, rng -> gen_irt(rng, hp), 100; vars = irt_vars, M,
			ndraws = 500, nchains = 2, seed = s, init = init_irt, sampler = irt_nuts(500),
			derived = irt_draws!), [] => (() -> label) => :hyperpriors)
		for (label, hp, s) in [("chapter", hp_chapter, 51), ("tighter", hp_tight, 52)]])
	thr_irt = sbc_gamma_threshold(100, M)
	tab_irt = combine(groupby(sbc_irt, [:hyperpriors, :variable]), :rank => (r -> sbc_gamma(r, M)) => :gamma,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
	tab_irt.passes = tab_irt.gamma .> thr_irt
	(seconds = t_sbc_irt, gamma_threshold_95 = thr_irt, table = tab_irt)
end

# ╔═╡ 31a712b2-c1db-57d1-b7c9-7676d8a5e636
sbc_plot(DataFrames.transform(filter(:hyperpriors => ==("chapter"), sbc_irt), :variable => ByRow(v -> "chapter: " * v) => :variable); M, ncols = 4)

# ╔═╡ 19709647-fe3a-5c53-979c-f6aed1d942bd
sbc_plot(DataFrames.transform(filter(:hyperpriors => ==("tighter"), sbc_irt), :variable => ByRow(v -> "tighter: " * v) => :variable); M, ncols = 4)

# ╔═╡ 3262a9bc-347d-5376-82ec-cfc52d6f564a
md"
With only 100 simulations per setting this check can find only large miscalibrations. With Turing all fourteen test quantities pass, with the chapter's hyperpriors (44% of the fits with divergent transitions; CmdStan 49%) and with the tighter ones (28%; CmdStan 36%). With CmdStan, on the same simulated exams, ``\mu_\beta`` failed with the tighter hyperpriors; with 14 checks at the 5% level about one failure is expected by chance, and the two samplers agreeing on the other 13 fits that picture. The clearest signal here is the sampler diagnostics: many simulated exams give posteriors (hierarchical scales near zero, the funnel of Section 12.3) that the sampler cannot explore without divergences at the default settings, with either sampler. (``\hat{R}`` above 1.01 in about 75% of the fits, with 2 chains of 500 draws, CmdStan 90% with 4 chains of 250, mostly reflects the strict threshold for short chains.)
"


# ╔═╡ bca1b12c-8c87-59f6-9027-08e936da4cb2
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, for one representative simulated exam: the first exam of the run with the tighter hyperpriors. Both samplers use 4 chains of 4000 draws after a warmup of 1000: the posterior has funnels and heavy tails (some items' difficulties), and with 1000 draws per chain the Monte Carlo error of a few means is above 0.1 posterior sd. Only the parameters Stan saves are compared (not the unconstrained `alpha_raw`, `beta_raw` and `gamma_raw`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 96b8d65b-747a-52d9-9081-dfaa086a23bf
begin
	irt_data = gen_irt(Xoshiro(52), hp_tight)[2]
	post_irt = irt_draws!(posterior_df(turing_sample(irt(irt_data); ndraws = 4000, rng = Xoshiro(1), init = init_irt, sampler = irt_nuts(1000))))
	turing_summary(select(post_irt, [:mu_beta, :sigma_alpha, :sigma_beta, :sigma_gamma]))
end

# ╔═╡ f14c8c6f-4410-50f5-b046-ecb065546d3f
stan_irt = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta, mu_sigma_gamma;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta, sigma_gamma;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
  vector<offset=1, multiplier=sigma_gamma>[K] gamma;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  gamma ~ normal(1, sigma_gamma);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  sigma_gamma ~ exponential(1/mu_sigma_gamma);
  y ~ bernoulli(0.25 + 0.75*inv_logit(gamma[item] .* (alpha[student] - beta[item])));
}
";

# ╔═╡ b4aa5805-a5a8-551c-be4e-73836548f9bb
# Set to true to fit the Stan models and compare them with the Turing results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 3b17554b-b29d-5303-83d5-676cc0300047
if compare_stan
	using CmdStan
end

# ╔═╡ e4576a8c-36f0-5910-81b5-22266633f7bd
if compare_stan
	res_irt = compare_with_stan("irt_discrimination", stan_irt, irt_data, post_irt; method = Sample(; num_samples = 4000), init = 0.1, seed = 1)
	(max_abs_z = maximum(abs, res_irt.comparison.z), comparison = res_irt.comparison)
end

# ╔═╡ c3473fec-8526-5a64-885a-113798a51bf4
if compare_stan
	stan_comparison = vcat(res_irt.comparison; cols = :union)
end

# ╔═╡ 40919ca6-af4c-5e47-8243-edef2eb09218
md" ###### Elapsed times in seconds: `turing_s` is the Turing run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 7203c6ca-c6b0-563d-9375-4977b755275f
if compare_stan
	stan_timing = DataFrame([res_irt.timing])
end

# ╔═╡ Cell order:
# ╠═2cb86761-2435-5e67-b373-22aef0a7714f
# ╠═6efc6cc6-2ade-5e0e-8a7f-58a593afed12
# ╠═df7299ea-0d83-5fb1-82c3-bad5f393ce71
# ╟─6b5c9c63-abcf-5580-b955-7a96bf800f88
# ╟─4ed1483e-c526-5386-b9fe-1d9d3f495dd0
# ╠═baad7ccc-b802-5198-b653-e069f255908d
# ╟─912da936-0e19-5883-9503-5b41b62b0e67
# ╠═1de4fd00-dadd-55ea-885d-1a4b2c7181f4
# ╟─72e7ce71-e24a-538c-bf09-62552389e1f8
# ╟─ce1d32fe-b0a0-5936-b09f-6abf18b27bdc
# ╠═a8c3a210-33bf-5dc3-a708-894266b31e9e
# ╟─178e8eab-7922-56ae-8882-ec60d08ab563
# ╠═eeba460b-c745-551d-81f2-0d1575045acd
# ╟─30f0df42-90c5-5784-bd5a-abe08804aab6
# ╠═167f5083-121c-5f0e-9861-6b6d11704640
# ╟─f0ade142-66c5-585b-9247-b30d6c73e4e1
# ╠═3fc979a5-9c80-5099-9493-3fc4beb60b27
# ╠═afb44a56-4100-5dae-98c1-025f5602bf6a
# ╠═31a712b2-c1db-57d1-b7c9-7676d8a5e636
# ╠═19709647-fe3a-5c53-979c-f6aed1d942bd
# ╟─3262a9bc-347d-5376-82ec-cfc52d6f564a
# ╟─bca1b12c-8c87-59f6-9027-08e936da4cb2
# ╠═96b8d65b-747a-52d9-9081-dfaa086a23bf
# ╠═f14c8c6f-4410-50f5-b046-ecb065546d3f
# ╠═b4aa5805-a5a8-551c-be4e-73836548f9bb
# ╠═3b17554b-b29d-5303-83d5-676cc0300047
# ╠═e4576a8c-36f0-5910-81b5-22266633f7bd
# ╠═c3473fec-8526-5a64-885a-113798a51bf4
# ╟─40919ca6-af4c-5e47-8243-edef2eb09218
# ╠═7203c6ca-c6b0-563d-9375-4977b755275f
