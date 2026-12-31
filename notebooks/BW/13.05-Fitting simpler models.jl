### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 92957c1d-b544-5f5a-b8e5-3bb7d445f757
using Pkg

# ╔═╡ 00368765-e582-514d-8227-bd4f0223c484
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ cb72d525-ee6f-53e3-8d79-b9108d5c1f15
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflow, Turing
	using MCMCChains: Chains
end

# ╔═╡ 32e2c44c-ffbd-576c-af59-9419ecc3a305
md" ## Chapter 13.5 - Approximate algorithms: fitting simpler models for computational purposes."

# ╔═╡ e4ae68fc-1758-55e0-9818-2abbde344c29
md" ##### Set page layout for notebook."

# ╔═╡ eb487da9-73cd-5c8f-ba7b-073fa01c82e3
notebook_layout()

# ╔═╡ 68d68b28-e7f0-59b9-89b7-2b7dc0806238
md"""
Section 13.5 of the book has no code; this notebook illustrates some of its simplifications with the hierarchical model for the Kilpisjärvi monthly temperatures of Section 12.3 (each year a group of three summer months): pinning the group-level scale to a fixed value, a strong prior as a soft constraint, and fitting a subset of the data.

The CmdStan notebook fits the four variants with Stan (`delta = 0.95`); here each is a Turing.jl run of the translation below, with the same target acceptance rate. The Stan program runs in the comparison section at the end (set `BWP_STAN=true`).
"""

# ╔═╡ a69c8665-a47a-512b-97b5-973ff1405ca3
begin
	kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';')
	months = ["temp.june", "temp.july", "temp.august"]
	hier_data(rows) = (N = 3length(rows), K = length(rows), x = repeat(1:length(rows); inner = 3),
		y = vec(permutedims(Matrix(kilpis[rows, months]))))
end;

# ╔═╡ 3032ebd8-2833-5f04-93a4-1d63d5aef1de
md"""###### The Stan program of the CmdStan notebook (`stan_hier`):
```stan
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] int<lower=1, upper=K> x;
  vector[N] y;
  int<lower=0, upper=2> mode;       // 0: estimate sigma0, 1: sigma0 fixed, 2: strong prior
  real<lower=0> sigma0_value;
}
parameters {
  real mu0;
  array[mode == 1 ? 0 : 1] real<lower=0> sigma0_par;
  vector[K] mu;
  real<lower=0> sigma;
}
transformed parameters {
  real sigma0 = mode == 1 ? sigma0_value : sigma0_par[1];
}
model {
  mu0 ~ normal(10, 10);
  if (mode == 0) sigma0_par ~ normal(0, 10);
  if (mode == 2) sigma0_par ~ normal(sigma0_value, 0.05);
  mu ~ normal(mu0, sigma0);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu[x], sigma);
}
```
###### The Turing translation: one model for the three variants, as the Stan program's `mode`. With `mode == 1` there is no parameter `sigma0` (Stan's zero-length `sigma0_par`) and the fixed value is used; `sigma0` is then added to the draws, as Stan's transformed parameter. The models have up to 65 parameters and are sampled with reverse-mode automatic differentiation."""

# ╔═╡ 2639d082-7ea5-5f64-9a1d-851444116b60
begin
	# mode: 0 estimate sigma0, 1 sigma0 fixed, 2 strong prior
	@model function hier(x, y, K, mode, sigma0_value)
		mu0 ~ Normal(10, 10)
		if mode == 0
			sigma0 ~ truncated(Normal(0, 10); lower = 0)
		elseif mode == 1
			sigma0 = sigma0_value
		else
			sigma0 ~ truncated(Normal(sigma0_value, 0.05); lower = 0)
		end
		mu ~ filldist(Normal(mu0, sigma0), K)
		sigma ~ LogNormal(0, 0.5)
		y ~ MvNormal(mu[x], sigma^2 * I)
	end
	hier(d::NamedTuple) = hier(d.x, d.y, d.K, d.mode, d.sigma0_value)
	hier_nuts = NUTS(1000, 0.95; adtype = AutoReverseDiff(; compile = true))
end;


# ╔═╡ a5092a4f-bb1d-57e9-b542-3c5721d8bf3a
hier_table = begin
	runs = [("full model", 1:nrow(kilpis), 0, 0.25), ("sigma0 fixed at 0.25", 1:nrow(kilpis), 1, 0.25),
		("sigma0 ~ normal(0.25, 0.05)", 1:nrow(kilpis), 2, 0.25), ("full model, every 3rd year", 1:3:nrow(kilpis), 0, 0.25)]
	hier_fits = map(runs) do (label, rows, mode, v)
		data = merge(hier_data(rows), (mode = mode, sigma0_value = v))
		t = @elapsed chn = turing_sample(hier(data); rng = Xoshiro(9), sampler = hier_nuts)
		post = posterior_df(chn)
		mode == 1 && (post.sigma0 = fill(v, nrow(post)))
		(; label, data, chn, post, t)
	end
	DataFrame(map(hier_fits) do (; label, data, chn, t)
		mu0 = draws_matrix(chn, "mu0")
		mu1 = draws_matrix(chn, "mu.1")
		s0 = data.mode == 1 ? nothing : draws_matrix(chn, "sigma0")
		(model = label, seconds = t, mu0_mean = mean(mu0), mu0_sd = std(vec(mu0)), mu1_mean = mean(mu1), mu1_sd = std(vec(mu1)),
		 ess_bulk_mu1 = ess_bulk(mu1), sigma0_median = isnothing(s0) ? missing : median(s0),
		 sigma0_rhat = isnothing(s0) ? missing : rhat(s0), sigma0_ess_bulk = isnothing(s0) ? missing : ess_bulk(s0),
		 divergent = divergences(chn))
	end)
end


# ╔═╡ 23f89153-5e9a-5392-a041-e2a055155163
md"
###### Not in the CmdStan notebook: the funnel of the centered parameterization shows in ``\sigma_0`` (the last columns: ``\widehat{R}`` above 1.01 and a bulk ESS of only about 80 for the full model). A non-centered version of the full model, ``\mu_k = \mu_0 + \sigma_0 \eta_k`` with ``\eta_k \sim \text{normal}(0, 1)``, samples without these problems and serves as the reference for ``\sigma_0``:
"

# ╔═╡ 5bdbd1e3-0978-5db4-82af-e56c4daa493e
begin
	@model function hier_nc(x, y, K)
		mu0 ~ Normal(10, 10)
		sigma0 ~ truncated(Normal(0, 10); lower = 0)
		eta ~ filldist(Normal(0, 1), K)
		sigma ~ LogNormal(0, 0.5)
		mu = mu0 .+ sigma0 .* eta
		y ~ MvNormal(mu[x], sigma^2 * I)
	end
	d_full = hier_fits[1].data
	chn_hier_nc = turing_sample(hier_nc(d_full.x, d_full.y, d_full.K); rng = Xoshiro(9),
		sampler = NUTS(1000, 0.8; adtype = AutoReverseDiff(; compile = true)))
	s0_nc = draws_matrix(chn_hier_nc, "sigma0")
	(sigma0_mean = mean(s0_nc), sigma0_median = median(s0_nc), sigma0_rhat = rhat(s0_nc), sigma0_ess_bulk = ess_bulk(s0_nc),
	 mu0_mean = mean(draws_matrix(chn_hier_nc, "mu0")), divergent = divergences(chn_hier_nc))
end


# ╔═╡ 625e453e-6a45-515b-99a4-8154f7a4dee4
md"
The non-centered reference puts the posterior median of ``\sigma_0`` at 0.30 (mean 0.33). The centered full model gets it only roughly: Turing's run is too high (median 0.41, ``\widehat{R}`` 1.03, bulk ESS 82) and Stan's, in the comparison section, too low (mean 0.28 against 0.33).

Pinning the group-level scale at 0.25 (the CmdStan notebook took it from Stan's posterior median, 0.24) removes the funnel: no divergent transitions, and the inference for the overall mean is practically unchanged. The uncertainty of the group means is understated (sd of ``\mu_1`` 0.29 against 0.45), as the uncertainty about ``\sigma_0`` is ignored and 0.25 is on the low side of its posterior. Unlike Stan's runs in the CmdStan notebook, where the ESS of the group means doubled, Turing's ESS of ``\mu_1`` is about the same for both (1500 against 1400); the gain shows in ``\sigma_0``, which is no longer sampled. The strong prior behaves similarly while still letting ``\sigma_0`` move a little (``\widehat{R}`` 1.01, ESS about 630). Fitting a third of the years is faster, but it also illustrates the book's warning that simplifications can backfire: with fewer groups ``\sigma_0`` is less well determined and the funnel is worse (``\widehat{R}`` 1.13, bulk ESS 24, 7 divergent transitions here and about 400 in Stan's run).
"


# ╔═╡ b22a402c-b03c-5e74-ab9c-f17e6124d163
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors side by side (`z`: difference of the means in Stan posterior sds). The program is run for each of the four variants. For the full model and the model for every third year, the posterior means of the centered parameterization differ by more than 0.1 posterior sd between the two samplers, most for ``\sigma_0``: the funnel is not sampled reliably by either (see the reference cell below the comparison). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 1f3e6fba-fdca-5409-b59d-5ec07d0544dd
stan_hier = "
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] int<lower=1, upper=K> x;
  vector[N] y;
  int<lower=0, upper=2> mode;       // 0: estimate sigma0, 1: sigma0 fixed, 2: strong prior
  real<lower=0> sigma0_value;
}
parameters {
  real mu0;
  array[mode == 1 ? 0 : 1] real<lower=0> sigma0_par;
  vector[K] mu;
  real<lower=0> sigma;
}
transformed parameters {
  real sigma0 = mode == 1 ? sigma0_value : sigma0_par[1];
}
model {
  mu0 ~ normal(10, 10);
  if (mode == 0) sigma0_par ~ normal(0, 10);
  if (mode == 2) sigma0_par ~ normal(sigma0_value, 0.05);
  mu ~ normal(mu0, sigma0);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu[x], sigma);
}
";

# ╔═╡ b95ff4a8-8089-55cc-9260-a016349b8896
# Set to true to fit the Stan model and compare it with the Turing result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 90988297-41f9-535a-a501-02013ba71383
if compare_stan
	using CmdStan
end

# ╔═╡ 8b545750-4aae-5272-aafb-b3bc8405ae90
if compare_stan
	res_hier = [compare_with_stan("hier: " * f.label, stan_hier, f.data, f.post;
		method = Sample(; delta = 0.95), seed = 9, params = setdiff(Symbol.(names(f.post)), f.data.mode == 1 ? [:sigma0] : Symbol[])) for f in hier_fits]
	vcat([r.comparison for r in res_hier]...)
end

# ╔═╡ f3978d4c-84f4-50bc-9d92-312814714144
if compare_stan
	let
		s0(post) = "sigma0" in names(post) ? post.sigma0 : missing
		DataFrame(model = [f.label for f in hier_fits[[1, 4]]],
			sigma0_mean_turing = [mean(hier_fits[i].post.sigma0) for i in [1, 4]],
			sigma0_mean_stan = [mean(posterior_df(res_hier[i].fit).sigma0) for i in [1, 4]],
			sigma0_mean_noncentered_turing = [mean(s0_nc), missing],
			divergent_turing = [divergences(hier_fits[i].chn) for i in [1, 4]],
			divergent_stan = [sum(sampler_diagnostics(res_hier[i].fit).divergent) for i in [1, 4]])
	end
end

# ╔═╡ 2ff83b80-5545-588b-888a-beca9a83bac8
if compare_stan
	stan_comparison = vcat([r.comparison for r in res_hier]...; cols = :union)
end

# ╔═╡ 885c3452-2fd5-587b-9569-e5fc7ead118a
md" ###### Elapsed times in seconds: `turing_s` is the Turing run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ b96eb53b-1715-593e-bad3-384b0e4feeca
if compare_stan
	stan_timing = DataFrame([r.timing for r in res_hier])
end

# ╔═╡ Cell order:
# ╠═92957c1d-b544-5f5a-b8e5-3bb7d445f757
# ╠═00368765-e582-514d-8227-bd4f0223c484
# ╠═cb72d525-ee6f-53e3-8d79-b9108d5c1f15
# ╟─32e2c44c-ffbd-576c-af59-9419ecc3a305
# ╟─e4ae68fc-1758-55e0-9818-2abbde344c29
# ╠═eb487da9-73cd-5c8f-ba7b-073fa01c82e3
# ╟─68d68b28-e7f0-59b9-89b7-2b7dc0806238
# ╠═a69c8665-a47a-512b-97b5-973ff1405ca3
# ╟─3032ebd8-2833-5f04-93a4-1d63d5aef1de
# ╠═2639d082-7ea5-5f64-9a1d-851444116b60
# ╠═a5092a4f-bb1d-57e9-b542-3c5721d8bf3a
# ╟─23f89153-5e9a-5392-a041-e2a055155163
# ╠═5bdbd1e3-0978-5db4-82af-e56c4daa493e
# ╟─625e453e-6a45-515b-99a4-8154f7a4dee4
# ╟─b22a402c-b03c-5e74-ab9c-f17e6124d163
# ╠═1f3e6fba-fdca-5409-b59d-5ec07d0544dd
# ╠═b95ff4a8-8089-55cc-9260-a016349b8896
# ╠═90988297-41f9-535a-a501-02013ba71383
# ╠═8b545750-4aae-5272-aafb-b3bc8405ae90
# ╠═f3978d4c-84f4-50bc-9d92-312814714144
# ╠═2ff83b80-5545-588b-888a-beca9a83bac8
# ╟─885c3452-2fd5-587b-9569-e5fc7ead118a
# ╠═b96eb53b-1715-593e-bad3-384b0e4feeca
