### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9538e447-db1b-50d9-9ba6-88523c1857b4
using Pkg

# ╔═╡ 91185f44-69f1-5d66-b944-de659b11d54d
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ 6d2a4d71-d10c-5790-af2f-ba2a818c5cca
begin
	# Graphics related packages
	using CairoMakie

	# Optimization (L-BFGS) for the variational approximations
	using Optim

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflowTuringPlutoSupport
end

# ╔═╡ 1cc33bb2-b8d7-59c6-9e5b-6bfcd104d89d
md" ## Chapter 13.2 - Approximate algorithms: variational inference and Pathfinder."

# ╔═╡ dcc2be20-be18-51e9-a9a4-3c51de690441
md" ##### Set page layout for notebook."

# ╔═╡ 51f6ed6c-6a5b-5a99-b8db-6b0bffae9521
notebook_layout()

# ╔═╡ 091ac5f4-1a4c-5652-a3b9-d054beda3b42
md"""
Section 13.2 of the book has no code; this notebook illustrates it with ADVI (mean-field and full-rank) and Pathfinder: their accuracy for the bioassay posterior, checked with the Pareto ``\hat{k}`` of the importance ratios; multi-path Pathfinder on a bimodal posterior; and Pathfinder draws as initial values for MCMC.

The CmdStan notebook uses CmdStan's `Variational` and `Pathfinder` methods.

* `advi` below is Turing's own variational inference, `vi`, with a normal family on the unconstrained scale: mean-field (diagonal covariance, `q_meanfield_gaussian`) or full-rank (`q_fullrank_gaussian`). It maximizes the evidence lower bound (ELBO) with stochastic gradients, as Stan's ADVI.
* `pathfinder` follows the L-BFGS path from a starting point to the mode, and takes the normal approximation with the largest ELBO along it, as Stan's Pathfinder. Stan's Pathfinder builds the covariance at each point of the path from the L-BFGS history; here it is the inverse negative Hessian at that point (computed with ForwardDiff), which is simple but only practical for models with few parameters. (The Julia package Pathfinder.jl, which works with Turing models, is not part of this project.)

The Stan programs are shown as Stan code, each followed by its Turing.jl translation; they run in the comparison section at the end of the notebook (set `BWP_STAN=true`), where CmdStan's own ADVI and Pathfinder are shown as well.
"""


# ╔═╡ 0c021fe2-ea2c-5398-a39f-f44c3888414c
begin
	bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	bioassay_data = (J = nrow(bioassay), x = bioassay.dose, N = bioassay.batch_size, y = bioassay.deaths)
end;

# ╔═╡ 830e8f41-afd1-5863-976b-8c4830438d45
md"""###### The Stan program of the CmdStan notebook (`stan_bioassay`):
```stan
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  alpha ~ normal(0, 5);
  beta ~ normal(0, 10);
  y ~ binomial_logit(N, alpha + beta * x);
}
```
###### The Turing translation: `BinomialLogit` works on the logit scale, as Stan's `binomial_logit`."""

# ╔═╡ 86c4a028-1f28-56dc-a299-3d96f8a73c19
begin
	@model function bioassay_model(x, N, y)
		alpha ~ Normal(0, 5)
		beta ~ Normal(0, 10)
		for j in eachindex(y)
			y[j] ~ BinomialLogit(N[j], alpha + beta * x[j])
		end
	end
	m_bio = bioassay_model(bioassay_data.x, bioassay_data.N, bioassay_data.y)
end;


# ╔═╡ 36578be7-ce5e-57c6-a939-16671de09757
begin
	using Optim
	import BayesianWorkflowTuringPlutoSupport.ForwardDiff
	# the log density that Turing samples, on the unconstrained scale with the log Jacobian, as Stan's lp__
	unconstrained(model) = (DP = Turing.DynamicPPL;
		DP.LogDensityFunction(model, DP.getlogjoint_internal, DP.LinkAll(); adtype = AutoForwardDiff()))
	logdensity(ℓ, q) = Turing.DynamicPPL.LogDensityProblems.logdensity(ℓ, q)
	# All parameters of the models in this notebook are unconstrained, so the draws need no transformation.
	# ADVI: log_p__ is the log density of each draw, log_g__ that of the approximation, as CmdStan's `Variational`
	function advi(model, names; family = q_meanfield_gaussian, iterations = 5000, draws = 4000, rng)
		q = vi(rng, model, family, iterations; show_progress = false).q
		ℓ, X = unconstrained(model), rand(rng, q, draws)
		df = DataFrame(permutedims(X), names)
		df.log_p__ = [logdensity(ℓ, x) for x in eachcol(X)]
		df.log_g__ = [logpdf(q, x) for x in eachcol(X)]
		df
	end
	# Single-path Pathfinder with exact Hessians, from the starting point `init`
	function pathfinder(model, names; init, draws = 1000, n_elbo = 200, rng)
		ℓ = unconstrained(model)
		f(x) = -logdensity(ℓ, x)
		res = optimize(f, (G, x) -> ForwardDiff.gradient!(G, f, x), collect(Float64, init), LBFGS(),
			Optim.Options(store_trace = true, extended_trace = true))
		best, best_elbo = nothing, -Inf
		for tr in Optim.trace(res)
			x = tr.metadata["x"]
			H = Symmetric(ForwardDiff.hessian(f, x))
			(all(isfinite, H) && isposdef(H)) || continue
			q = MvNormal(x, Symmetric(inv(H)))
			Z = rand(rng, q, n_elbo)
			elbo = mean(-f(z) for z in eachcol(Z)) - mean(logpdf(q, Z))
			if isfinite(elbo) && elbo > best_elbo
				best, best_elbo = q, elbo
			end
		end
		X = rand(rng, best, draws)
		df = DataFrame(permutedims(X), names)
		df.lp__ = [logdensity(ℓ, x) for x in eachcol(X)]
		df.lp_approx__ = logpdf(best, X)
		df
	end
	chn_bio = turing_sample(m_bio; ndraws = 4000, rng = Xoshiro(1))
	nuts = posterior_df(chn_bio)
	mf = advi(m_bio, ["alpha", "beta"]; family = q_meanfield_gaussian, rng = Xoshiro(1))
	fr = advi(m_bio, ["alpha", "beta"]; family = q_fullrank_gaussian, rng = Xoshiro(1))
	# 4 paths from random starting points in (-2, 2), as Stan's default, 1000 draws each
	pf = let rng = Xoshiro(1)
		reduce(vcat, [pathfinder(m_bio, ["alpha", "beta"]; init = 4 .* rand(rng, 2) .- 2, rng) for _ in 1:4])
	end
	k_of(lr) = importance_weights(lr)[2]
	DataFrame(method = ["NUTS", "ADVI mean-field", "ADVI full-rank", "Pathfinder (4 paths, no resampling)"],
		mean_beta = [mean(nuts.beta), mean(mf.beta), mean(fr.beta), mean(pf.beta)],
		sd_beta = [std(nuts.beta), std(mf.beta), std(fr.beta), std(pf.beta)],
		cor_alpha_beta = [cor(nuts.alpha, nuts.beta), cor(mf.alpha, mf.beta), cor(fr.alpha, fr.beta), cor(pf.alpha, pf.beta)],
		pareto_k = [missing, k_of(mf.log_p__ .- mf.log_g__), k_of(fr.log_p__ .- fr.log_g__), k_of(pf.lp__ .- pf.lp_approx__)])
end


# ╔═╡ 0844d1e5-844d-59d6-8fc5-17ddf33f577b
md"
Mean-field ADVI ignores the correlation of ``\alpha`` and ``\beta`` and underestimates the uncertainty (sd of ``\beta`` 2.7 against 3.9); the full-rank version captures the correlation but is still too narrow (3.1), and Pathfinder, whose draws are centered at the mode, captures the correlation but its mean of ``\beta`` is too low (6.4 against 8.8). No normal approximation has the long right tail of ``\beta``. The Pareto ``\hat{k}`` of the importance ratios ``\log p - \log q`` tells how far off each approximation is (above 0.7 the importance weights cannot fix it): here about 0.3 for mean-field and 0.5 for full-rank ADVI, and about 0.3 for Pathfinder. The comparison section at the end shows the same quantities for CmdStan's ADVI and Pathfinder: its Pathfinder agrees (mean of ``\beta`` 6.4), and its ADVI, whose stochastic optimization stops before the optimum of the ELBO, is wider (sd 3.3 mean-field, 3.6 full-rank). ``\hat{k}`` of approximations this rough varies a lot between runs.
"


# ╔═╡ 5565a0e1-6851-5b2d-a843-49fd1808dbfc
let
	f = Figure(; size = (1100, 330))
	for (j, (label, d)) in enumerate([("NUTS", nuts), ("ADVI mean-field", mf), ("ADVI full-rank", fr), ("Pathfinder", pf)])
		ax = Axis(f[1, j]; title = label, xlabel = "alpha", ylabel = j == 1 ? "beta" : "")
		scatter!(ax, d.alpha, d.beta; markersize = 2, color = (:steelblue, 0.4))
		xlims!(ax, -4, 8); ylims!(ax, -10, 40)
	end
	f
end

# ╔═╡ 660c7db7-d164-5441-98a5-cd8a527db9d3
md" ### Multi-path Pathfinder and multimodality."

# ╔═╡ 600308eb-9e72-59ab-9a00-04cd766fb6ce
md"
The bimodal ``t_4`` example of Section 12.3: data from a mixture of normals at ``\pm 5``, model ``y \sim t_4(\mu, 1)``. Each Pathfinder path starts at a different random initial value; the single-path approximations show which modes are found, and the importance weights estimate their relative mass:
"

# ╔═╡ 3effdee0-d8f8-5060-97c9-f067df2864aa
md"""###### The Stan program of the CmdStan notebook (`stan_t4`):
```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 100);
  y ~ student_t(4, mu, 1);
}
```
###### The Turing translation: Stan's `student_t(4, mu, 1)` is `TDist(4)` shifted by `mu`."""

# ╔═╡ 7a75a72b-8733-5863-a384-96f39cc6ddc8
@model function t4(y)
	mu ~ Normal(0, 100)
	for i in eachindex(y)
		y[i] ~ LocationScale(mu, 1, TDist(4))
	end
end


# ╔═╡ 61a843f6-a48a-5bee-87f2-65b7eea9452d
begin
	rng_mm = Xoshiro(124)
	z_mm = rand(rng_mm, 100) .< 0.5
	y_mm = ifelse.(z_mm, -5, 5) .+ randn(rng_mm, 100)
	m_t4 = t4(y_mm)
	# 8 paths from starting points in (-10, 10), as Stan's `init = 10.0`
	pf_mm = let rng = Xoshiro(5)
		reduce(vcat, [insertcols!(pathfinder(m_t4, ["mu"]; init = 20 .* rand(rng, 1) .- 10, rng), :path__ => p) for p in 1:8])
	end
	combine(groupby(pf_mm, :path__), :mu => mean => :mean_mu, :mu => std => :sd_mu)
end

# ╔═╡ db390d9a-5c38-5b1f-8d35-27912dceda11
let
	w, k = importance_weights(pf_mm.lp__ .- pf_mm.lp_approx__)
	(pareto_k = k, weight_mode_negative = sum(w[pf_mm.mu .< 0]), weight_mode_positive = sum(w[pf_mm.mu .> 0]))
end

# ╔═╡ 8253d483-cd05-5d3e-9c31-f903528e106b
md"
Initial values drawn from (-10, 10) send the paths to both modes (here four to each). Within each mode the normal approximation is good, so the importance weights can estimate how the mass is shared between the modes, and here they put essentially all of it on the positive mode (the weight of the negative mode is about ``10^{-21}``). That is right: 53 of the 100 points are in the positive cluster, and each point in the far cluster costs about 8.2 in log likelihood, so the negative mode is lower by a factor of about ``e^{-6 \cdot 8.2} \approx 10^{-21}``. MCMC chains stuck in the negative mode (as in Section 12.3) would get this badly wrong; Pathfinder's importance weights discard that mode.
"

# ╔═╡ c2d56f74-6c2e-574e-b8b0-27ca9b379522
md"
###### Not in the CmdStan notebook: the posterior of ``\mu``, sampled with Turing from a starting value in the positive mode (all chains; 4 × 4000 draws, so that the Monte Carlo error of the comparison with Stan at the end is small).
"

# ╔═╡ ceaa900d-9561-59b2-880f-c1925360e7ff
begin
	chn_t4 = turing_sample(m_t4; ndraws = 4000, rng = Xoshiro(5), init = (mu = 5.0,))
	post_t4 = posterior_df(chn_t4)
	turing_summary(chn_t4)
end

# ╔═╡ 75f918fc-94a2-52c7-9be5-375f1b78147c
md" ### Pathfinder for initial values."

# ╔═╡ 82d3a0ae-915d-5a4f-80de-b1ae2b40a3dc
md"
The Poisson regression with large predictor values of Section 12.3, where default initial values left some of Stan's chains stuck, and Turing's as well when they start as Stan's (uniform on (-2, 2) for each parameter). Pathfinder draws as initial values for the four chains (each chain started at its own draw):
"


# ╔═╡ 0a8db294-6404-5622-b741-7afd850cbb54
md"""###### The Stan program of the CmdStan notebook (`stan_poisson_glm`):
```stan
data {
  int<lower=0> N;
  array[N] int<lower=0> y;
  matrix[N, 1] x;
}
parameters {
  real alpha;
  vector[1] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ poisson_log_glm(x, alpha, beta);
}
```
###### The Turing translation: `poisson_log_glm(x, alpha, beta)` is `LogPoisson` of `alpha + x * beta`; `beta` is a vector of length 1, as in the Stan program (its draws are named `beta.1`)."""

# ╔═╡ b8c76f6e-f22f-509d-9c16-c79ff76fba8c
@model function poisson_glm(x, y)
	alpha ~ Normal(0, 10)
	beta ~ filldist(Normal(0, 10), size(x, 2))
	eta = alpha .+ x * beta
	for i in eachindex(y)
		y[i] ~ LogPoisson(eta[i])
	end
end


# ╔═╡ da50af7e-e281-5949-98fd-f4afb8fc7f22
begin
	rng_p = Xoshiro(125)
	x_p = 3000 .* rand(rng_p, 100) .- 1000
	y_p = rand.(rng_p, Poisson.(exp.(1 .+ 0.0005 .* x_p)))
	pois_data = (N = 100, y = y_p, x = reshape(x_p, :, 1))
	m_pois = poisson_glm(pois_data.x, pois_data.y)
	chn_default = turing_sample(m_pois; rng = Xoshiro(6), init = InitFromUniform(-2.0, 2.0))
	pf_p = pathfinder(m_pois, ["alpha", "beta.1"]; init = 0.002 .* rand(Xoshiro(6), 2) .- 0.001, rng = Xoshiro(6))
	# each chain starts at its own Pathfinder draw
	chn_pf = turing_sample(m_pois; rng = Xoshiro(6),
		init = [(alpha = pf_p.alpha[c], beta = [pf_p[c, "beta.1"]]) for c in 1:4])
	DataFrame(map([("default initial values", chn_default), ("Pathfinder initial values", chn_pf)]) do (label, chn)
		x = draws_matrix(chn, "beta.1")
		(run = label, rhat = rhat(x), ess_bulk = ess_bulk(x), chain_means = string.(round.(vec(mean(x; dims = 1)); sigdigits = 3)))
	end)
end


# ╔═╡ 5a90fbdb-c28a-5780-a2e9-5716be3599e1
md"
With default initial values one of Turing's chains is stuck (``\beta \approx -0.047``), so ``\widehat{R}`` is 1.54, as in the book's example. Started at the Pathfinder draws, all four chains agree (``\widehat{R}`` 1.01, bulk ESS about 480), with ``\beta`` about 0.00055, close to the 0.0005 used to simulate the data.
"


# ╔═╡ 6f563fb3-c3c1-54ef-ad23-e8df7fbcbd28
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors side by side (`z`: difference of the means in Stan posterior sds); the ``t_4`` and Poisson models are sampled from a starting value in the posterior's mode (for the ``t_4`` model in the positive mode), as the Turing runs. CmdStan's ADVI and Pathfinder, as run in the CmdStan notebook, are shown next to the versions above. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ edc30893-c4bb-559e-8b9e-c2de78c48dc5
stan_bioassay = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  alpha ~ normal(0, 5);
  beta ~ normal(0, 10);
  y ~ binomial_logit(N, alpha + beta * x);
}
";

# ╔═╡ 49b2960a-d978-5178-aadd-7a782bfea5e6
stan_t4 = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 100);
  y ~ student_t(4, mu, 1);
}
";

# ╔═╡ 46ac388d-fc7a-55ac-8450-a50e5e0108d5
stan_poisson_glm = "
data {
  int<lower=0> N;
  array[N] int<lower=0> y;
  matrix[N, 1] x;
}
parameters {
  real alpha;
  vector[1] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ poisson_log_glm(x, alpha, beta);
}
";

# ╔═╡ d4f7782a-0468-575d-aae8-dee2d2e2d1ed
# Set to true to fit the Stan model and compare it with the Turing result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ a9e53c7e-ecf2-52f8-ac14-62255e540842
if compare_stan
	using CmdStan
end

# ╔═╡ 266c46f8-85b3-537d-ab46-60a4f95e1e09
if compare_stan
	res_bio = compare_with_stan("bioassay", stan_bioassay, bioassay_data, nuts;
		method = Sample(; num_samples = 4000), seed = 1)
	res_bio.comparison
end

# ╔═╡ 4f1dec02-8158-5fcc-9dea-744678b14eca
vi_cmdstan = if compare_stan
	let
		m = res_bio.model
		smf = DataFrame(stan(m, Variational(; algorithm = :meanfield, output_samples = 4000); data = bioassay_data, seed = 1))
		sfr = DataFrame(stan(m, Variational(; algorithm = :fullrank, output_samples = 4000); data = bioassay_data, seed = 1))
		spf = DataFrame(stan(m, Pathfinder(; num_paths = 4, psis_resample = false); data = bioassay_data, seed = 1))
		DataFrame(method = ["ADVI mean-field", "ADVI full-rank", "Pathfinder"],
			mean_beta = [mean(mf.beta), mean(fr.beta), mean(pf.beta)],
			mean_beta_cmdstan = [mean(smf.beta), mean(sfr.beta), mean(spf.beta)],
			sd_beta = [std(mf.beta), std(fr.beta), std(pf.beta)],
			sd_beta_cmdstan = [std(smf.beta), std(sfr.beta), std(spf.beta)],
			pareto_k = [k_of(mf.log_p__ .- mf.log_g__), k_of(fr.log_p__ .- fr.log_g__), k_of(pf.lp__ .- pf.lp_approx__)],
			pareto_k_cmdstan = [k_of(smf.log_p__ .- smf.log_g__), k_of(sfr.log_p__ .- sfr.log_g__), k_of(spf.lp__ .- spf.lp_approx__)])
	end
end

# ╔═╡ 208a1181-6f36-5f3f-bf37-f82d5431a4b4
if compare_stan
	res_t4 = compare_with_stan("t4", stan_t4, (N = 100, y = y_mm), post_t4;
		method = Sample(; num_samples = 4000), seed = 5, init = (mu = 5.0,))
	res_t4.comparison
end

# ╔═╡ 8915308b-43ff-5a16-b9ee-a5042483ffc1
if compare_stan
	res_pois = compare_with_stan("poisson_glm", stan_poisson_glm, pois_data, posterior_df(chn_pf);
		seed = 6, init = (alpha = 1.0, beta = [0.0005]))
	res_pois.comparison
end

# ╔═╡ 5ec68186-b257-52f7-bf7a-33f096528fae
if compare_stan
	stan_comparison = vcat(res_bio.comparison, res_t4.comparison, res_pois.comparison; cols = :union)
end

# ╔═╡ 9338f406-636b-59c7-a883-a19ca37feab6
md" ###### Elapsed times in seconds: `turing_s` is the Turing run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ d023bf5c-4d2e-5c9c-82d8-dea77609e882
if compare_stan
	stan_timing = DataFrame([res_bio.timing, res_t4.timing, res_pois.timing])
end

# ╔═╡ Cell order:
# ╠═9538e447-db1b-50d9-9ba6-88523c1857b4
# ╠═91185f44-69f1-5d66-b944-de659b11d54d
# ╠═6d2a4d71-d10c-5790-af2f-ba2a818c5cca
# ╟─1cc33bb2-b8d7-59c6-9e5b-6bfcd104d89d
# ╟─dcc2be20-be18-51e9-a9a4-3c51de690441
# ╠═51f6ed6c-6a5b-5a99-b8db-6b0bffae9521
# ╟─091ac5f4-1a4c-5652-a3b9-d054beda3b42
# ╠═0c021fe2-ea2c-5398-a39f-f44c3888414c
# ╟─830e8f41-afd1-5863-976b-8c4830438d45
# ╠═86c4a028-1f28-56dc-a299-3d96f8a73c19
# ╠═36578be7-ce5e-57c6-a939-16671de09757
# ╟─0844d1e5-844d-59d6-8fc5-17ddf33f577b
# ╠═5565a0e1-6851-5b2d-a843-49fd1808dbfc
# ╟─660c7db7-d164-5441-98a5-cd8a527db9d3
# ╟─600308eb-9e72-59ab-9a00-04cd766fb6ce
# ╟─3effdee0-d8f8-5060-97c9-f067df2864aa
# ╠═7a75a72b-8733-5863-a384-96f39cc6ddc8
# ╠═61a843f6-a48a-5bee-87f2-65b7eea9452d
# ╠═db390d9a-5c38-5b1f-8d35-27912dceda11
# ╟─8253d483-cd05-5d3e-9c31-f903528e106b
# ╟─c2d56f74-6c2e-574e-b8b0-27ca9b379522
# ╠═ceaa900d-9561-59b2-880f-c1925360e7ff
# ╟─75f918fc-94a2-52c7-9be5-375f1b78147c
# ╟─82d3a0ae-915d-5a4f-80de-b1ae2b40a3dc
# ╟─0a8db294-6404-5622-b741-7afd850cbb54
# ╠═b8c76f6e-f22f-509d-9c16-c79ff76fba8c
# ╠═da50af7e-e281-5949-98fd-f4afb8fc7f22
# ╟─5a90fbdb-c28a-5780-a2e9-5716be3599e1
# ╟─6f563fb3-c3c1-54ef-ad23-e8df7fbcbd28
# ╠═edc30893-c4bb-559e-8b9e-c2de78c48dc5
# ╠═49b2960a-d978-5178-aadd-7a782bfea5e6
# ╠═46ac388d-fc7a-55ac-8450-a50e5e0108d5
# ╠═d4f7782a-0468-575d-aae8-dee2d2e2d1ed
# ╠═a9e53c7e-ecf2-52f8-ac14-62255e540842
# ╠═266c46f8-85b3-537d-ab46-60a4f95e1e09
# ╠═4f1dec02-8158-5fcc-9dea-744678b14eca
# ╠═208a1181-6f36-5f3f-bf37-f82d5431a4b4
# ╠═8915308b-43ff-5a16-b9ee-a5042483ffc1
# ╠═5ec68186-b257-52f7-bf7a-33f096528fae
# ╟─9338f406-636b-59c7-a883-a19ca37feab6
# ╠═d023bf5c-4d2e-5c9c-82d8-dea77609e882
