### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 38c9f3ac-8ff3-58a7-80f8-a96b77224704
using Pkg

# ╔═╡ 5c5c4ea0-1963-5f89-b7a4-3d5931a34d32
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ 4fce71fb-35bb-51d4-bfaf-2919d9f6878e
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflowTuringPlutoSupport
end

# ╔═╡ eaa74e95-2753-5e11-9e45-e6a82950634c
md" ## Chapter 14.4 - Simulation-based calibration checking: exercises 14.3 and 14.4."

# ╔═╡ 71819f68-af59-507f-81a0-626b606b2481
md" ##### Set page layout for notebook."

# ╔═╡ 8a7fb997-1e55-57b8-b2c0-18e3dc0213a9
notebook_layout()

# ╔═╡ 3e67ff41-a484-5398-b218-1e7f855b24f6
md"""
SBC for the bioassay model of Section 3.5 with normal(0, ``\sigma_0``) priors for several ``\sigma_0`` (14.3) and with the design (number of groups, rats per group, doses) as input (14.4). The SBC function is the one of exercise 14.2.

The CmdStan notebook fits each simulated dataset with CmdStan through `sbc_run` of BayesianWorkflowCmdStanPlutoSupport. Here `turing_sbc_run` of the support package does the same with Turing.jl: it takes the same arguments as `sbc_run`, except that the `StanModel` is replaced by a function that builds the Turing model for a dataset, and it returns the same table. The simulated datasets are the same as in the CmdStan notebook (same generators, same seeds). The Stan program is run once, for one representative dataset, in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""


# ╔═╡ 0a36adb9-e488-5c02-b641-80f62b999b5e
M = 99;

# ╔═╡ 603ea836-00c2-505c-a865-706089ffc3cd
function sbc_table(sbc; by = :variable)
	combine(groupby(sbc, by), :rank => (r -> sbc_gamma(r, M)) => :gamma, :rank => length => :simulations,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
end;

# ╔═╡ e4167a32-3479-5e99-941c-9172d5751b9c
md"""###### The Stan program of the CmdStan notebook (`stan_bio`):
```stan
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
  real<lower=0> sigma0;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(0, sigma0);
  b ~ normal(0, sigma0);
  y ~ binomial_logit(N, a + b * x);
}
```
###### The Turing translation: with Stan's `<lower=0>` on `b` its normal(0, ``\sigma_0``) prior is a half-normal. The second method of `bio_sbc` builds it for a simulated dataset."""

# ╔═╡ 3fd9b522-ebcf-529c-a2e8-fe104be42639
begin
	@model function bio_sbc(x, N, y, sigma0)
		a ~ Normal(0, sigma0)
		b ~ truncated(Normal(0, sigma0); lower = 0)
		for j in eachindex(y)
			y[j] ~ BinomialLogit(N[j], a + b * x[j])
		end
	end
	bio_sbc(data::NamedTuple) = bio_sbc(data.x, data.N, data.y, data.sigma0)
end;


# ╔═╡ 391cedae-7ea5-547f-ac8d-6ca5cc3549d9
begin
	bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	# the SBC function: priors normal(0, sigma0), b > 0, and the design (x, n) as inputs
	function sbc_bioassay(; sigma0 = 5.0, x = bioassay.dose, n = bioassay.batch_size, S = 500, seed = 20)
		gen(rng) = begin
			a, b = sigma0 * randn(rng), abs(sigma0 * randn(rng))
			((a = a, b = b), (J = length(x), x = x, N = n, y = rand.(rng, Binomial.(n, logistic.(a .+ b .* x))), sigma0 = sigma0))
		end
		turing_sbc_run(bio_sbc, gen, S; vars = ["a", "b"], M, ndraws = 250, seed)
	end
end;

# ╔═╡ e683b938-5efb-5bc8-9b97-a6da70e2b889
md" ### Exercise 14.3: priors normal(0, ``\sigma_0``)."

# ╔═╡ 2486fe93-967c-5a60-98a5-80b60e8b501e
begin
	sbc_s0 = reduce(vcat, [DataFrames.transform(sbc_bioassay(; sigma0 = s0, S = 300, seed = 30 + round(Int, s0)), [] => (() -> s0) => :sigma0) for s0 in [0.5, 2.0, 5.0, 25.0, 100.0]])
	sbc_table(sbc_s0; by = [:sigma0, :variable])
end

# ╔═╡ 3309cf72-cae2-5256-9b8f-8871e2cf8e0f
sbc_plot(DataFrames.transform(sbc_s0, [:sigma0, :variable] => ByRow((s, v) -> "σ₀ = $s: $v") => :variable); M, ncols = 4,
	title = "Bioassay model with normal(0, σ₀) priors")

# ╔═╡ 66dcb5ab-0d45-51a5-8908-14511b47ca24
md"
For large ``\sigma_0`` most simulated datasets are separated (all or none of the rats die in each group, with the switch between two doses), the posterior of ``b`` is mostly the prior's long tail, and the sampler has more trouble: 73% of the fits have divergences for ``\sigma_0 = 25`` and 95% for ``\sigma_0 = 100`` (about the same fractions as with CmdStan), and for ``\sigma_0 = 100`` the ranks of ``b`` just fail the check (``\gamma`` 0.00307 against a threshold of 0.00309). As with CmdStan ``a`` also fails for ``\sigma_0 = 5`` (``\gamma`` 0.0004), although the same prior passed in exercise 14.2 with other simulations: 11% of those fits have divergences, and the posteriors that are not fully explored decide whether the check passes. A small ``\sigma_0 = 0.5`` passes, but with 19% of fits with divergences: there the prior pulls ``b`` against its bound at zero.
"


# ╔═╡ d0045a21-d952-52b6-8e34-3892b3700eb2
md" ### Exercise 14.4: the design as input."

# ╔═╡ 9caa70fd-f0f9-5d41-955f-c00b6da023fa
md"
``J`` groups with log-doses evenly spaced over ``[-1, 1]``, ``n`` rats per group, priors normal(0, 5). ``\gamma`` (smallest over ``a`` and ``b``) and the fraction of fits with divergent transitions:
"

# ╔═╡ a682435a-93e4-5191-8276-294cf6342461
begin
	designs = [(J = J, n = n) for J in [2, 4, 10] for n in [1, 5, 50]]
	sbc_design = reduce(vcat, map(designs) do d
		r = sbc_bioassay(; x = collect(range(-1, 1; length = d.J)), n = fill(d.n, d.J), S = 200, seed = 40 + 10d.J + d.n)
		DataFrames.transform(r, [] => (() -> d.J) => :J, [] => (() -> d.n) => :n)
	end)
	tab = combine(groupby(sbc_design, [:J, :n]), [:variable, :rank] => ((v, r) -> minimum(sbc_gamma(r[v .== w], M) for w in ["a", "b"])) => :min_gamma,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
	tab.calibrated = tab.min_gamma .> sbc_gamma_threshold(200, M; prob = 0.975)
	tab
end

# ╔═╡ 7ff2cbc4-eb66-5aef-9834-219c6eabbfb0
md"
The threshold here is for the smaller of two ``\gamma``'s (a 97.5% band for each, about 95% for the pair). With Turing all nine designs pass. With CmdStan one failed: ``J = 10`` groups with ``n = 1`` rat each. With nine designs checked at the 5% level, one borderline failure is not unusual. Larger ``n`` gives more divergences (up to 41% of the fits for ``J = 2``, ``n = 50``) but still passes with 200 simulations, a reminder that a passing check only rules out miscalibrations large enough to show up in that many simulations.
"


# ╔═╡ 96d9585f-6015-56f4-bd91-0a2b82b62871
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, for one representative dataset: the first simulated dataset with normal(0, 5) priors and the design of the data (exercise 14.3). Both samplers use 4 chains of 1000 draws. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ e601b847-77fd-53e8-8a9f-5ab94395f229
begin
	bio_data = let rng = Xoshiro(35), sigma0 = 5.0, x = bioassay.dose, n = bioassay.batch_size
		a, b = sigma0 * randn(rng), abs(sigma0 * randn(rng))
		(J = length(x), x = x, N = n, y = rand.(rng, Binomial.(n, logistic.(a .+ b .* x))), sigma0 = sigma0)
	end
	post_bio = posterior_df(turing_sample(bio_sbc(bio_data); rng = Xoshiro(1)))
	model_summary(post_bio, [:a, :b])
end

# ╔═╡ ce499a6c-7d8c-581f-97cc-7005061a45e9
stan_bio = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
  real<lower=0> sigma0;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(0, sigma0);
  b ~ normal(0, sigma0);
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ 50278131-56c3-5b38-91ca-616381af6dfc
# Set to true to fit the Stan models and compare them with the Turing results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ de798252-0280-5305-b354-dff3155f0ac7
if compare_stan
	using CmdStan
end

# ╔═╡ e6650152-e368-5e36-8ffd-b3eed4c4690f
if compare_stan
	res_bio = compare_with_stan("bioassay", stan_bio, bio_data, post_bio; seed = 1)
	res_bio.comparison
end

# ╔═╡ d3aa2e4d-ffda-5a7e-bb02-73cff702cf18
if compare_stan
	stan_comparison = vcat(res_bio.comparison; cols = :union)
end

# ╔═╡ e1e3ae23-d79c-5638-9a05-cc4f62389f5a
md" ###### Elapsed times in seconds: `turing_s` is the Turing run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 3b7d7d57-a3f6-5d24-9b18-2d724f3832a0
if compare_stan
	stan_timing = DataFrame([res_bio.timing])
end

# ╔═╡ Cell order:
# ╠═38c9f3ac-8ff3-58a7-80f8-a96b77224704
# ╠═5c5c4ea0-1963-5f89-b7a4-3d5931a34d32
# ╠═4fce71fb-35bb-51d4-bfaf-2919d9f6878e
# ╟─eaa74e95-2753-5e11-9e45-e6a82950634c
# ╟─71819f68-af59-507f-81a0-626b606b2481
# ╠═8a7fb997-1e55-57b8-b2c0-18e3dc0213a9
# ╟─3e67ff41-a484-5398-b218-1e7f855b24f6
# ╠═0a36adb9-e488-5c02-b641-80f62b999b5e
# ╠═603ea836-00c2-505c-a865-706089ffc3cd
# ╟─e4167a32-3479-5e99-941c-9172d5751b9c
# ╠═3fd9b522-ebcf-529c-a2e8-fe104be42639
# ╠═391cedae-7ea5-547f-ac8d-6ca5cc3549d9
# ╟─e683b938-5efb-5bc8-9b97-a6da70e2b889
# ╠═2486fe93-967c-5a60-98a5-80b60e8b501e
# ╠═3309cf72-cae2-5256-9b8f-8871e2cf8e0f
# ╟─66dcb5ab-0d45-51a5-8908-14511b47ca24
# ╟─d0045a21-d952-52b6-8e34-3892b3700eb2
# ╟─9caa70fd-f0f9-5d41-955f-c00b6da023fa
# ╠═a682435a-93e4-5191-8276-294cf6342461
# ╟─7ff2cbc4-eb66-5aef-9834-219c6eabbfb0
# ╟─96d9585f-6015-56f4-bd91-0a2b82b62871
# ╠═e601b847-77fd-53e8-8a9f-5ab94395f229
# ╠═ce499a6c-7d8c-581f-97cc-7005061a45e9
# ╠═50278131-56c3-5b38-91ca-616381af6dfc
# ╠═de798252-0280-5305-b354-dff3155f0ac7
# ╠═e6650152-e368-5e36-8ffd-b3eed4c4690f
# ╠═d3aa2e4d-ffda-5a7e-bb02-73cff702cf18
# ╟─e1e3ae23-d79c-5638-9a05-cc4f62389f5a
# ╠═3b7d7d57-a3f6-5d24-9b18-2d724f3832a0
