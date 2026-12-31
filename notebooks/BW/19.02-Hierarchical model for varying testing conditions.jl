### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 4c2397fb-b2b6-4be9-966f-e68a24e39a1d
using Pkg

# ╔═╡ 5b4c9ea5-4870-437d-8585-3287bc5f011b
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ e1f2bd65-8cda-4958-bd0c-11d19fa03b30
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflow, Turing
	using MCMCChains: Chains
end

# ╔═╡ 0801f8a5-ca6c-4e23-941f-4e24391b740b
md" ## Chapter 19.3 - Building up to a hierarchical model, coronavirus testing: hierarchical model for varying testing conditions."

# ╔═╡ c4360cae-47c4-4b21-9e29-e26008db6bc0
md" ##### Set page layout for notebook."

# ╔═╡ 32a48111-5b07-4394-a661-f2db041f8433
notebook_layout()

# ╔═╡ 847b2ce3-08e7-4ac3-803a-f0a50bc04084
md"""
Section 19.3 of the book: the 13 specificity and 3 sensitivity studies may have different specificities and sensitivities, so they get a hierarchical model on the logit scale (Figure 19.3), first with weak ``\text{normal}^+(0, 1)`` and then with stronger ``\text{normal}^+(0, 0.3)`` priors on the scales; and the power-scaling sensitivity of the weak-prior model (Figure 19.4).

The Stan program of the CmdStan notebook is translated to Turing.jl; the Stan program itself runs in the comparison section at the end of the notebook.
"""

# ╔═╡ 578bc1c7-14f0-444b-b899-6d287c9932f0
md"
Stan's `vector<offset=mu, multiplier=sigma>[K] a` samples ``a`` on the unconstrained scale ``a^{\text{raw}} = (a - \mu)/\sigma``. The Turing model below does the same explicitly: it samples `logit_spec_raw` and `logit_sens_raw` with a normal(0, 1) prior, which is ``a \sim \text{normal}(\mu, \sigma)`` plus the log Jacobian of ``a = \mu + \sigma a^{\text{raw}}``, and `add_affine!` adds `logit_spec.1`, … to the draws, with Stan's names.

``\text{logit}(\gamma_j) \sim \text{normal}(\mu_\gamma, \sigma_\gamma)`` and ``\text{logit}(\delta_j) \sim \text{normal}(\mu_\delta, \sigma_\delta)``, where study 1 is the prevalence study itself (no calibration data, ``y = n = 0``), with ``\mu \sim \text{normal}(4, 2)`` and ``\sigma \sim \text{normal}^+(0, \tau)``.
"

# ╔═╡ 07a4b473-d473-41d0-b37b-db4f5d0e9bad
md"""###### The Stan model of the CmdStan notebook (`stan_santa_clara_hier`):
```stan
data {
  int y_sample;
  int n_sample;
  int J_spec;
  int J_sens;
  array[J_spec] int y_spec;
  array[J_spec] int n_spec;
  array[J_sens] int y_sens;
  array[J_sens] int n_sens;
  real logit_spec_prior_scale;
  real logit_sens_prior_scale;
}
parameters {
  real<lower=0, upper=1> p;
  real mu_logit_spec;
  real mu_logit_sens;
  real<lower=0> sigma_logit_spec;
  real<lower=0> sigma_logit_sens;
  vector<offset=mu_logit_spec, multiplier=sigma_logit_spec>[J_spec] logit_spec;
  vector<offset=mu_logit_sens, multiplier=sigma_logit_sens>[J_sens] logit_sens;
}
transformed parameters {
  vector[J_spec] spec = inv_logit(logit_spec);
  vector[J_sens] sens = inv_logit(logit_sens);
  real p_sample = p * sens[1] + (1 - p) * (1 - spec[1]);
}
model {
  y_sample ~ binomial(n_sample, p_sample);
  y_spec ~ binomial(n_spec, spec);
  y_sens ~ binomial(n_sens, sens);
  logit_spec ~ normal(mu_logit_spec, sigma_logit_spec);
  logit_sens ~ normal(mu_logit_sens, sigma_logit_sens);
  sigma_logit_spec ~ normal(0, logit_spec_prior_scale);
  sigma_logit_sens ~ normal(0, logit_sens_prior_scale);
  mu_logit_spec ~ normal(4, 2); // weak prior on mean of dist of specificity
  mu_logit_sens ~ normal(4, 2); // weak prior on mean of dist of sensitivity
}
generated quantities {
  real log_lik = binomial_lpmf(y_sample | n_sample, p_sample);
  real lprior = normal_lpdf(mu_logit_spec | 4, 2) +
                normal_lpdf(mu_logit_sens | 4, 2); 
}
```
###### The Turing translation: `binomial(n, inv_logit(x))` is `BinomialLogit(n, x)` (for study 1, with ``n = 0``, its log density is 0). Stan's `normal(0, s)` prior on a `<lower=0>` scale is a half-normal. `add_hier_gq!` adds the transformed parameters and the generated quantities `log_lik` and `lprior` to the draws.
"""

# ╔═╡ f37e3dfb-4047-44f4-9a06-c21eba842d83
begin
	@model function santa_clara_hier(d)
		p ~ Uniform(0, 1)
		mu_logit_spec ~ Normal(4, 2)
		mu_logit_sens ~ Normal(4, 2)
		sigma_logit_spec ~ truncated(Normal(0, d.logit_spec_prior_scale); lower = 0)
		sigma_logit_sens ~ truncated(Normal(0, d.logit_sens_prior_scale); lower = 0)
		logit_spec_raw ~ filldist(Normal(0, 1), d.J_spec)
		logit_sens_raw ~ filldist(Normal(0, 1), d.J_sens)
		logit_spec = mu_logit_spec .+ sigma_logit_spec .* logit_spec_raw
		logit_sens = mu_logit_sens .+ sigma_logit_sens .* logit_sens_raw
		p_sample = p * logistic(logit_sens[1]) + (1 - p) * (1 - logistic(logit_spec[1]))
		d.y_sample ~ Binomial(d.n_sample, p_sample; check_args = false)
		for j in 1:d.J_spec
			d.y_spec[j] ~ BinomialLogit(d.n_spec[j], logit_spec[j])
		end
		for j in 1:d.J_sens
			d.y_sens[j] ~ BinomialLogit(d.n_sens[j], logit_sens[j])
		end
	end

	# Stan's transformed parameters and generated quantities, from the draws
	function add_hier_gq!(post, d)
		add_affine!(post, "logit_spec", "logit_spec_raw", 14; offset = "mu_logit_spec", multiplier = "sigma_logit_spec")
		add_affine!(post, "logit_sens", "logit_sens_raw", 4; offset = "mu_logit_sens", multiplier = "sigma_logit_sens")
		for j in 1:14
			post[!, "spec.$j"] = logistic.(post[!, "logit_spec.$j"])
		end
		for j in 1:4
			post[!, "sens.$j"] = logistic.(post[!, "logit_sens.$j"])
		end
		post.p_sample = post.p .* post[!, "sens.1"] .+ (1 .- post.p) .* (1 .- post[!, "spec.1"])
		post.log_lik = logpdf.(Binomial.(d.n_sample, post.p_sample), d.y_sample)
		post.lprior = logpdf.(Normal(4, 2), post.mu_logit_spec) .+ logpdf.(Normal(4, 2), post.mu_logit_sens)
		post
	end
end;


# ╔═╡ 9bd10c4c-03f8-48c6-9f2e-3df898b0c0c3
md"
As in the CmdStan notebook 10,000 draws per chain and a target acceptance rate of 0.99 (Stan's `delta = 0.99`, the second argument of `NUTS`); 1,000 warmup iterations instead of Stan's 10,000.
"


# ╔═╡ 0470257e-d296-4f05-abcc-524253a10b3e
begin
	santaclara_data = (y_sample = 50, n_sample = 3330,
		J_spec = 14, y_spec = [0, 368, 30, 70, 1102, 300, 311, 500, 198, 99, 29, 146, 105, 50],
		n_spec = [0, 371, 30, 70, 1102, 300, 311, 500, 200, 99, 31, 150, 108, 52],
		J_sens = 4, y_sens = [0, 78, 27, 25], n_sens = [0, 85, 37, 35],
		logit_spec_prior_scale = 1.0, logit_sens_prior_scale = 1.0)
	nuts_99 = NUTS(1000, 0.99)
	chn_3a = turing_sample(santa_clara_hier(santaclara_data); ndraws = 10_000, rng = Xoshiro(1234), sampler = nuts_99)
	fit_3a = add_hier_gq!(posterior_df(chn_3a), santaclara_data)
	(divergent = divergences(chn_3a), draws = nrow(fit_3a))
end

# ╔═╡ 30a84ea9-e36c-4208-ab7f-f66024070024
md"
With the stronger priors, MCMC sometimes gets stuck in a minor mode, so the book initializes the chains with Pathfinder (as does the CmdStan notebook). Here every chain starts from sensible values instead: a prevalence of 1%, ``\mu_\gamma = 5``, ``\mu_\delta = 1.5``, scales of 0.3 and all study effects at the population mean.
"

# ╔═╡ 04ace1d0-0a77-4631-becd-98f38f152a4d
begin
	data_3b = merge(santaclara_data, (logit_spec_prior_scale = 0.3, logit_sens_prior_scale = 0.3))
	init_3b = (p = 0.01, mu_logit_spec = 5.0, mu_logit_sens = 1.5, sigma_logit_spec = 0.3, sigma_logit_sens = 0.3,
		logit_spec_raw = zeros(14), logit_sens_raw = zeros(4))
	chn_3b = turing_sample(santa_clara_hier(data_3b); ndraws = 10_000, rng = Xoshiro(1234), sampler = nuts_99, init = init_3b)
	fit_3b = add_hier_gq!(posterior_df(chn_3b), data_3b)
	(divergent = divergences(chn_3b), draws = nrow(fit_3b))
end

# ╔═╡ c65d68fb-2d6e-49ee-b797-ffcfa2fa1df1
md" #### Figure 19.3: posterior median and shortest 95% interval, weak (left) and strong (right) priors on the scales."

# ╔═╡ febcf603-b906-4e1f-b6cb-999cebcd8de1
let
	bounds = Dict("p" => (0, 1), "spec.1" => (0, 1), "sens.1" => (0, 1))
	summ(post, v) = let (lo, hi) = haskey(bounds, v) ? spin(post[:, v]; lower = 0, upper = 1) : spin(post[:, v])
		"$(round(median(post[:, v]); digits = 3)) ($(round(lo; digits = 3)), $(round(hi; digits = 3)))"
	end
	vars = ["p", "spec.1", "sens.1", "mu_logit_spec", "mu_logit_sens", "sigma_logit_spec", "sigma_logit_sens"]
	DataFrame(parameter = ["Prevalence, π", "Specificity, γ₁", "Sensitivity, δ₁", "μ_γ", "μ_δ", "σ_γ", "σ_δ"],
		weak_prior_scale_1 = [summ(fit_3a, v) for v in vars], strong_prior_scale_0_3 = [summ(fit_3b, v) for v in vars])
end

# ╔═╡ 4fcab062-4f95-4e77-87ff-9d36d9e58dd2
md"
The book: prevalence 0.016 (0.000, 0.160) with the weak and 0.013 (0.001, 0.021) with the strong priors; sensitivity ``\delta_1`` 0.797 (0.065, 1.000) and 0.821 (0.622, 0.959); ``\mu_\delta`` 1.54; ``\sigma_\gamma`` 1.62 and 0.72; ``\sigma_\delta`` 0.87 and 0.39.

The upper end of the weak-prior interval of the prevalence is poorly determined: the long right tail comes from the few draws with a very low sensitivity ``\delta_1``, and its endpoint varies between runs (here 9.1%, with 1 divergent transition; the CmdStan notebook found 9.5%, the book 16%). Either way, with the weak prior a prevalence far above the 1.5% positive rate is possible: only three sensitivity studies inform ``\sigma_\delta``, so the sensitivity at the new site could be very low, and then a low positive rate is consistent with a high prevalence. We do not believe these tests have sensitivities below 50%. A ``\text{normal}^+(0, 0.3)`` prior on the scales means that the sensitivity of a new experiment is typically in ``\text{logit}^{-1}(1.54 \pm 0.3) = (0.78, 0.86)``, which seems reasonable, and gives a prevalence between 0.1% and 2.1%.

#### Figure 19.4: power-scaling sensitivity of the hierarchical model with the weak priors.

`lprior` contains the normal(4, 2) priors on ``\mu_\gamma`` and ``\mu_\delta``.
"

# ╔═╡ c071c937-4b45-45c1-b640-91d2afb1e25c
powerscale_dens(fit_3a, ["p", "sens.1", "spec.1"]; xlims = [(0, 0.35), (0, 1), (0.98, 1)])

# ╔═╡ 78253288-91d7-4cbb-b3bf-64b19505490a
let
	shift(x, lr) = (sum(importance_weights(1.0 .* lr)[1] .* x) - sum(importance_weights(-0.5 .* lr)[1] .* x)) / std(x)
	DataFrame([(variable = v, prior = shift(fit_3a[:, v], fit_3a.lprior), likelihood = shift(fit_3a[:, v], fit_3a.log_lik),
		prior_k = importance_weights(1.0 .* fit_3a.lprior)[2]) for v in ["p", "sens.1", "spec.1"]])
end

# ╔═╡ 2d94bd75-c28a-4e78-ad45-6c96c1167b92
md"
(The table gives the change of the posterior mean between ``\alpha = 0.5`` and 2, in posterior sds.) The bulk of the prevalence posterior is not sensitive to power scaling of the prior, but its long tail is.
"

# ╔═╡ ec9dc8a3-a93e-4dbb-a27c-27c4eb884585
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for both prior scales with the settings of the CmdStan notebook (10,000 warmup iterations and 10,000 draws per chain, `delta = 0.99`, Pathfinder inits for the strong priors), and both posteriors side by side. Only the constrained parameters are compared (Stan does not save the unconstrained `logit_spec_raw` and `logit_sens_raw`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 427a64bf-9e1f-47ef-bf09-cff0094e1509
stan_santa_clara_hier = "
data {
  int y_sample;
  int n_sample;
  int J_spec;
  int J_sens;
  array[J_spec] int y_spec;
  array[J_spec] int n_spec;
  array[J_sens] int y_sens;
  array[J_sens] int n_sens;
  real logit_spec_prior_scale;
  real logit_sens_prior_scale;
}
parameters {
  real<lower=0, upper=1> p;
  real mu_logit_spec;
  real mu_logit_sens;
  real<lower=0> sigma_logit_spec;
  real<lower=0> sigma_logit_sens;
  vector<offset=mu_logit_spec, multiplier=sigma_logit_spec>[J_spec] logit_spec;
  vector<offset=mu_logit_sens, multiplier=sigma_logit_sens>[J_sens] logit_sens;
}
transformed parameters {
  vector[J_spec] spec = inv_logit(logit_spec);
  vector[J_sens] sens = inv_logit(logit_sens);
  real p_sample = p * sens[1] + (1 - p) * (1 - spec[1]);
}
model {
  y_sample ~ binomial(n_sample, p_sample);
  y_spec ~ binomial(n_spec, spec);
  y_sens ~ binomial(n_sens, sens);
  logit_spec ~ normal(mu_logit_spec, sigma_logit_spec);
  logit_sens ~ normal(mu_logit_sens, sigma_logit_sens);
  sigma_logit_spec ~ normal(0, logit_spec_prior_scale);
  sigma_logit_sens ~ normal(0, logit_sens_prior_scale);
  mu_logit_spec ~ normal(4, 2); // weak prior on mean of dist of specificity
  mu_logit_sens ~ normal(4, 2); // weak prior on mean of dist of sensitivity
}
generated quantities {
  real log_lik = binomial_lpmf(y_sample | n_sample, p_sample);
  real lprior = normal_lpdf(mu_logit_spec | 4, 2) +
                normal_lpdf(mu_logit_sens | 4, 2); 
}
";

# ╔═╡ b425bb55-dc80-409a-a6b5-f9c4e7479278
# Set to true to fit the Stan model and compare it with the Turing results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 0fd772a9-b2ee-4c33-8254-54075f27c6e6
if compare_stan
	using CmdStan
end

# ╔═╡ 71630f84-8ba0-42ef-8404-1bb8768c3849
if compare_stan
	begin
		stan_sampler = Sample(; num_samples = 10_000, num_warmup = 10_000, delta = 0.99)
		res_3a = compare_with_stan("santa_clara_hier_weak", stan_santa_clara_hier, santaclara_data, fit_3a;
			method = stan_sampler, seed = 1234)
		pth_3b = stan(StanModel("santa_clara_hier_pth", stan_santa_clara_hier), Pathfinder(; num_paths = 10, max_lbfgs_iters = 100);
			data = data_3b, seed = 1234)
		res_3b = compare_with_stan("santa_clara_hier_strong", stan_santa_clara_hier, data_3b, fit_3b;
			method = stan_sampler, seed = 1234, init = pth_3b)
		stan_comparison = vcat(res_3a.comparison, res_3b.comparison; cols = :union)
	end
end

# ╔═╡ 7dd356e8-f629-46fc-b5c9-626bf3d13cc5
if compare_stan
	combine(groupby(stan_comparison, :model, sort = false), :z => (z -> maximum(abs, z)) => :max_abs_z)
end

# ╔═╡ 798cb1ea-6d7b-48b4-a9d7-23760ca51130
if compare_stan
	let
		ps = posterior_df(res_3a.fit).p
		(spin_p_weak_turing = spin(fit_3a.p; lower = 0, upper = 1), spin_p_weak_stan = spin(ps; lower = 0, upper = 1),
		 q975_turing = quantile(fit_3a.p, 0.975), q975_stan = quantile(ps, 0.975))
	end
end

# ╔═╡ 803e578d-8dc7-47c7-be12-dc381d09f07a
md"
The elapsed times of both runs, in seconds: `turing_s` is the Turing run (4 chains one after another; the first run of a model includes Julia's compilation of its code), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ d7c1df85-c638-41cc-b907-c7926e6dc7e5
if compare_stan
	stan_timing = DataFrame([res_3a.timing, res_3b.timing])
end

# ╔═╡ Cell order:
# ╠═4c2397fb-b2b6-4be9-966f-e68a24e39a1d
# ╠═5b4c9ea5-4870-437d-8585-3287bc5f011b
# ╠═e1f2bd65-8cda-4958-bd0c-11d19fa03b30
# ╟─0801f8a5-ca6c-4e23-941f-4e24391b740b
# ╟─c4360cae-47c4-4b21-9e29-e26008db6bc0
# ╠═32a48111-5b07-4394-a661-f2db041f8433
# ╟─847b2ce3-08e7-4ac3-803a-f0a50bc04084
# ╟─578bc1c7-14f0-444b-b899-6d287c9932f0
# ╟─07a4b473-d473-41d0-b37b-db4f5d0e9bad
# ╠═f37e3dfb-4047-44f4-9a06-c21eba842d83
# ╟─9bd10c4c-03f8-48c6-9f2e-3df898b0c0c3
# ╠═0470257e-d296-4f05-abcc-524253a10b3e
# ╟─30a84ea9-e36c-4208-ab7f-f66024070024
# ╠═04ace1d0-0a77-4631-becd-98f38f152a4d
# ╟─c65d68fb-2d6e-49ee-b797-ffcfa2fa1df1
# ╠═febcf603-b906-4e1f-b6cb-999cebcd8de1
# ╟─4fcab062-4f95-4e77-87ff-9d36d9e58dd2
# ╠═c071c937-4b45-45c1-b640-91d2afb1e25c
# ╠═78253288-91d7-4cbb-b3bf-64b19505490a
# ╟─2d94bd75-c28a-4e78-ad45-6c96c1167b92
# ╟─ec9dc8a3-a93e-4dbb-a27c-27c4eb884585
# ╠═427a64bf-9e1f-47ef-bf09-cff0094e1509
# ╠═b425bb55-dc80-409a-a6b5-f9c4e7479278
# ╠═0fd772a9-b2ee-4c33-8254-54075f27c6e6
# ╠═71630f84-8ba0-42ef-8404-1bb8768c3849
# ╠═7dd356e8-f629-46fc-b5c9-626bf3d13cc5
# ╠═798cb1ea-6d7b-48b4-a9d7-23760ca51130
# ╟─803e578d-8dc7-47c7-be12-dc381d09f07a
# ╠═d7c1df85-c638-41cc-b907-c7926e6dc7e5
