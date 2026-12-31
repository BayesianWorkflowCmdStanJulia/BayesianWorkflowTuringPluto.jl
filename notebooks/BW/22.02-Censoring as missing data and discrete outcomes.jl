### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ eca988e8-79d4-588c-8f17-cece5c987968
using Pkg

# ╔═╡ c2edf9c2-38a7-5404-a67e-96d8beb7c04a
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ 9795c476-97bf-5ed9-9182-976a5cd6ae29
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflow, Turing
	using MCMCChains: Chains
end

# ╔═╡ f9ab82d2-093a-5761-b115-6e7be28ae2b7
md" ## Chapter 22.3-22.4 - Incremental development and testing, black cat adoptions: censoring as missing data and discrete outcomes."

# ╔═╡ dee39ceb-5a5b-58dc-bc4f-74cfcd58b375
md" ##### Set page layout for notebook."

# ╔═╡ f9e30b0d-c75d-51bd-a0fe-59c570300d15
notebook_layout()

# ╔═╡ a5748faf-fee7-5e67-a385-7484831d2a71
md"""
Sections 22.3 (second part) and 22.4 of the book: two other ways to handle the censored cats, imputing the unknown adoption times as parameters, and modeling the event (adoption or censoring) as a Poisson count with the waiting time as exposure. All should give the same inference as the censoring model of notebook 22.01.

The Stan programs of the CmdStan notebook are translated to Turing.jl models; the Stan programs themselves run in the comparison section at the end of the notebook.
"""


# ╔═╡ 77826ced-c132-52dd-a0ec-b1d235d24bfa
begin
	cats = CSV.read(bw_datadir("cat_adoptions", "austin_cats.csv"), DataFrame; delim = ';')
	cats_data = (N = nrow(cats), days = cats.days_to_event, adopted = Int.(cats.out_event .== "Adoption"),
		color = ifelse.(cats.color .== "Black", 1, 2))
	(cats = nrow(cats), adopted = sum(cats_data.adopted), censored = sum(1 .- cats_data.adopted), black = sum(cats_data.color .== 1))
end

# ╔═╡ 6eb836a1-afed-5cb9-9c0f-fe49babf4955
begin
	# simulate n cats with a constant daily adoption probability p[color]; cats still waiting at day cens are censored
	function sim_cats(n, p; cens = Inf, rng = Random.default_rng())
		color = rand(rng, 1:2, n)
		days = [rand(rng, Geometric(p[c])) + 1 for c in color]
		adopted = Int.(days .< cens)
		(N = n, days = Int.(min.(days, cens)), color = color, adopted = adopted)
	end
	# posterior summary of the adoption probabilities of a Turing result
	p_summary(r, vars = ["p.1", "p.2"]) = filter(row -> row.parameters in vars, turing_summary(r))
end;

# ╔═╡ 95833529-c373-5350-a655-4ddf7dc15b7f
md"""
###### The censoring model of notebook 22.01, the reference for the other versions (`stan_censored`):
```stan
// all events, including censored
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  array[N] int days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    } else {
      target += log((1-P)^days[i]);
    }
  }
}
```
###### The Turing translation, as in notebook 22.01: ``\log((1-p)^{d-1} p) = (d - 1) \log(1 - p) + \log p`` and ``\log((1-p)^d) = d \log(1 - p)``.
"""


# ╔═╡ 9a6dd45d-e7c4-54ae-ac43-d957ecda9fd6
@model function adoptions_censored(d)
	p ~ filldist(Beta(1, 10), 2)
	lp = 0.0
	for i in eachindex(d.days)
		P = p[d.color[i]]
		if d.adopted[i] == 1
			lp += (d.days[i] - 1) * log1p(-P) + log(P)
		else
			lp += d.days[i] * log1p(-P)
		end
	end
	@addlogprob! lp
end;


# ╔═╡ d476650a-71f8-5c52-9a37-bcb311e57c9e
begin
	sim2 = sim_cats(1000, [0.01, 0.02]; cens = 50, rng = Xoshiro(6))
	chn_cens_sim2 = turing_sample(adoptions_censored(sim2); rng = Xoshiro(123))
	chn_cens = turing_sample(adoptions_censored(cats_data); rng = Xoshiro(123))
	post_cens_sim2, post_cens = posterior_df(chn_cens_sim2), posterior_df(chn_cens)
	(simulated = p_summary(chn_cens_sim2), real = p_summary(chn_cens))
end

# ╔═╡ 0fcfa216-884e-5e4c-a474-8d01dca3cd7b
md"""
### Censoring as missing data

Each unknown adoption time is a parameter with the censoring time as lower bound, and has the same geometric density as the observed times (here continuous). The book's first version declares a parameter for every cat and pins those of the adopted cats to the observed days with a `normal(days[i], 0.01)`:

```stan
// imputation version
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  vector[N] days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
  vector<lower=days>[N] days_imputed;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
      days_imputed[i] ~ normal(days[i],0.01);
    } else {
      target += log((1-P)^(days_imputed[i]-1) * P);
    }
  }
}
```
###### The Turing translation. A Turing parameter vector with a different lower bound per element would need one prior per cat, which is slow for thousands of cats, so the parameters are ``z_i = \log(\text{days\_imputed}_i - \text{days}_i)``, with a flat prior on the whole real line, which is what Stan does internally; the model adds the log Jacobian ``\sum_i z_i`` of ``\text{days\_imputed} = \text{days} + e^z`` itself. `days_imputed` is computed from the draws afterwards. Stan's loop over the cats is written with sums: per color, all cats contribute ``\log p_k`` and ``(d_i - 1) \log(1 - p_k)``, with ``d_i`` the observed days of an adopted cat and ``\text{days\_imputed}_i = d_i + e^{z_i}`` of a censored cat; the sums over ``e^{z_i}`` are dot products with 0/1 indicator vectors. This is the same log density as Stan's loop, but much faster with ReverseDiff, which the 1002 parameters need. The chains start at ``p = 0.02`` with the imputed times just above the observed days.
"""

# ╔═╡ 13e4d9cb-688f-51ce-8ed8-1602efc0eb03
begin
	# the sums over the cats of each color k that depend on the data only
	function color_sums(d)
		a = d.adopted .== 1
		sums(sel) = [(n = count(sel .& (d.color .== k)), days = sum(d.days[sel .& (d.color .== k)] .- 1.0)) for k in 1:2]
		(adopted = sums(a), censored = sums(.!a))
	end
	@model function adoptions_imputation(d)
		p ~ filldist(Beta(1, 10), 2)
		z ~ filldist(Flat(), d.N)
		e = exp.(z)                   # days_imputed - days
		@addlogprob! sum(z)           # log Jacobian of days_imputed = days + exp(z)
		# adopted and censored cats of each color: (d - 1) log(1 - p) + log(p), d = days or days_imputed
		s = color_sums(d)
		for k in 1:2
			censored_k = Float64.((d.adopted .== 0) .& (d.color .== k))
			@addlogprob! (s.adopted[k].n + s.censored[k].n) * log(p[k]) +
				(s.adopted[k].days + s.censored[k].days + dot(censored_k, e)) * log1p(-p[k])
		end
		# days_imputed[i] ~ normal(days[i], 0.01) for the adopted cats
		@addlogprob! -dot(Float64.(d.adopted), e .^ 2) / (2 * 0.01^2)
	end
	nuts_rd = NUTS(1000, 0.8; adtype = AutoReverseDiff(; compile = true))
	# the imputed times from the draws of z
	function days_imputed!(post, days; name = "days_imputed")
		imputed = DataFrame(["$name.$i" => days[i] .+ exp.(post[!, "z.$i"]) for i in eachindex(days)])
		keep = select(post, Not(r"^z\."))
		metadata!(hcat(keep, imputed), "turing_elapsed", turing_elapsed(post); style = :note)
	end
end;


# ╔═╡ bded4037-bc91-57b1-9487-14a67de386a7
begin
	chn_imp_sim2 = turing_sample(adoptions_imputation(sim2); rng = Xoshiro(123), sampler = nuts_rd,
		init = (p = [0.02, 0.02], z = [a == 1 ? log(0.005) : log(20.0) for a in sim2.adopted]))
	post_imp_sim2 = days_imputed!(posterior_df(chn_imp_sim2), sim2.days)
	(seconds = round(turing_elapsed(chn_imp_sim2); digits = 1), summary = p_summary(chn_imp_sim2))
end

# ╔═╡ 786a41b7-3885-5f68-9bdc-1002c4a064c2
sampler_summary(chn_imp_sim2)

# ╔═╡ ec7f176b-e992-5916-9aaf-7ee70364f96f
md"""
The second version has parameters only for the censored cats, indexed by `censored`:

```stan
// imputation version with fewer parameters
data {
  int N;
  int N_censored;
  array[N_censored] int censored; // locations of censored observations
  array[N] int adopted;           // 1/0 indicator
  vector[N] days;                 // days until event
  array[N] int color;             // 1=black, 2=other
}
parameters {
  vector<lower=0,upper=1>[2] p;
  vector<lower=days[censored]>[N_censored] days_imputed;
}
model {
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    }
  }
  // censored values now in separate loop
  for (i in 1:N_censored) {
    real P = p[color[censored[i]]];
    target += log((1-P)^(days_imputed[i]-1) * P);
  }
}
```
###### The Turing translation, with ``z_i = \log(\text{days\_imputed}_i - \text{days}_{\text{censored}[i]})`` and the loops written with sums as above (for the 11,005 imputed times of the real cats): per color, the adopted cats contribute ``n_k \log p_k + \sum (d_i - 1) \log(1 - p_k)``, and the censored cats ``m_k \log p_k + \left(\sum (d_i - 1) + \sum e^{z_i}\right) \log(1 - p_k)``. Only the censored cats have a ``z_i``.
"""

# ╔═╡ a24c87e9-7877-559b-9c69-83b128680705
begin
	@model function adoptions_imputation_2(d)
		p ~ filldist(Beta(1, 10), 2)
		z ~ filldist(Flat(), d.N_censored)
		e = exp.(z)
		@addlogprob! sum(z)           # log Jacobian of days_imputed = days + exp(z)
		s = color_sums(d)
		for k in 1:2
			color_k = Float64.(d.color[d.censored] .== k)
			@addlogprob! (s.adopted[k].n + s.censored[k].n) * log(p[k]) +
				(s.adopted[k].days + s.censored[k].days + dot(color_k, e)) * log1p(-p[k])
		end
	end
	with_censored(d) = merge(d, (N_censored = sum(1 .- d.adopted), censored = findall(==(0), d.adopted)))
	init_imputation2(d) = (p = [0.02, 0.02], z = fill(log(20.0), d.N_censored))
end;


# ╔═╡ f8065429-8bff-5eba-99f5-5e00fc99dec6
begin
	sim2_c = with_censored(sim2)
	chn_imp2_sim2 = turing_sample(adoptions_imputation_2(sim2_c); rng = Xoshiro(123), sampler = nuts_rd, init = init_imputation2(sim2_c))
	post_imp2_sim2 = days_imputed!(posterior_df(chn_imp2_sim2), sim2.days[sim2_c.censored])
	(seconds = round(turing_elapsed(chn_imp2_sim2); digits = 1), summary = p_summary(chn_imp2_sim2))
end


# ╔═╡ 1bb90904-3541-53e3-b7b6-2f5f05e6f7f6
md"
Both recover ``p = (0.01, 0.02)``. With the real data, 11,005 imputed waiting times:
"

# ╔═╡ 18aaaa9d-2322-5eee-ad8a-2cfaf79cc79c
begin
	cats_c = with_censored(cats_data)
	chn_imp2 = turing_sample(adoptions_imputation_2(cats_c); rng = Xoshiro(123), sampler = nuts_rd, init = init_imputation2(cats_c))
	post_imp2 = days_imputed!(posterior_df(chn_imp2), cats_data.days[cats_c.censored])
	(seconds = round(turing_elapsed(chn_imp2); digits = 1), summary = p_summary(chn_imp2))
end


# ╔═╡ 53ea3543-ff7e-54b9-b16f-c50d3b2fde7b
sampler_summary(chn_imp2)

# ╔═╡ 5fa49b10-f83c-5302-a949-e65fe1296606
md"
Same inference as the marginalized censoring model, but with 11,005 extra parameters the sampling takes minutes instead of seconds (`seconds` above; the timing table at the end compares it with Stan).
"

# ╔═╡ 9cac1d21-7509-57c4-a344-579a99f8808f
md"""
### Discrete outcomes instead of durations

The event (1 for an adoption, 0 for censoring) is the number of adoptions observed in ``d_i`` days, with a constant rate ``\lambda``:

```math
y_i \sim \text{Poisson}(\lambda_{k[i]} d_i).
```

```stan
// poisson version
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  vector[N] days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0>[2] lambda;
}
model{
  lambda ~ exponential(10.0);
  adopted ~ poisson(lambda[color] .* days);
}
```
###### The Turing translation: Stan's `exponential(10.0)` (a rate) is `Exponential(1 / 10)` (a scale); `poisson(lambda[color] .* days)` is `Poisson(lambda[color[i]] * days[i])` per cat.
"""

# ╔═╡ 1a56f3bb-f8c8-5210-8df8-db4cbf975733
@model function adoptions_poisson(d)
	lambda ~ filldist(Exponential(1 / 10), 2)
	for i in eachindex(d.adopted)
		d.adopted[i] ~ Poisson(lambda[d.color[i]] * d.days[i]; check_args = false)
	end
end;


# ╔═╡ 7dc0c207-240a-579e-b4e5-8caff526a08f
begin
	chn_pois_sim2 = turing_sample(adoptions_poisson(sim2); rng = Xoshiro(123))
	chn_pois = turing_sample(adoptions_poisson(cats_data); rng = Xoshiro(123))
	post_pois_sim2, post_pois = posterior_df(chn_pois_sim2), posterior_df(chn_pois)
	(simulated = p_summary(chn_pois_sim2, ["lambda.1", "lambda.2"]), real = p_summary(chn_pois, ["lambda.1", "lambda.2"]))
end

# ╔═╡ eaac0ee7-ba50-562a-9e8b-2fb21d5188e1
md"
### All versions side by side

The posterior means of the daily adoption probabilities (for the Poisson model the rate ``\lambda``, which for small rates is close to the geometric ``p``):
"

# ╔═╡ 2d8cc5d8-208f-5fd8-b222-7103223be450
let
	m(post, v) = mean(post[:, v])
	DataFrame(model = ["censored (marginalized)", "imputation, all cats", "imputation, censored cats only", "Poisson"],
		sim_black = [m(post_cens_sim2, "p.1"), m(post_imp_sim2, "p.1"), m(post_imp2_sim2, "p.1"), m(post_pois_sim2, "lambda.1")],
		sim_other = [m(post_cens_sim2, "p.2"), m(post_imp_sim2, "p.2"), m(post_imp2_sim2, "p.2"), m(post_pois_sim2, "lambda.2")],
		real_black = [m(post_cens, "p.1"), missing, m(post_imp2, "p.1"), m(post_pois, "lambda.1")],
		real_other = [m(post_cens, "p.2"), missing, m(post_imp2, "p.2"), m(post_pois, "lambda.2")])
end

# ╔═╡ 8e255f46-47c0-5897-a3ba-df816cf3b76a
md"
The three ways of handling censoring give the same inference. The geometric probability ``p`` and the exponential rate ``\lambda`` are related by ``1 - p = e^{-\lambda}``, so ``\lambda`` is slightly larger than ``p``; the imputation version uses a continuous waiting time, whose tail integral is close to but not exactly the geometric ``(1 - p)^d``.
"

# ╔═╡ f8ede95d-5dda-5aae-88b0-546b96be265e
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl on the same data sets (seed 123, as in the CmdStan notebook), and both posteriors side by side. For the imputation models on the simulated cats all parameters are compared, the imputed times included; for the 11,005 imputed times of the real cats only ``p``. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 4ddf23c5-e34e-5476-aaec-126e1ca9d400
stan_censored = "
// all events, including censored
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  array[N] int days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    } else {
      target += log((1-P)^days[i]);
    }
  }
}
";

# ╔═╡ f9096603-7df7-508e-8044-994c4f78de5c
stan_imputation = "
// imputation version
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  vector[N] days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
  vector<lower=days>[N] days_imputed;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
      days_imputed[i] ~ normal(days[i],0.01);
    } else {
      target += log((1-P)^(days_imputed[i]-1) * P);
    }
  }
}
";

# ╔═╡ c305372a-694b-5673-ba5d-422af9069970
stan_imputation2 = "
// imputation version with fewer parameters
data {
  int N;
  int N_censored;
  array[N_censored] int censored; // locations of censored observations
  array[N] int adopted;           // 1/0 indicator
  vector[N] days;                 // days until event
  array[N] int color;             // 1=black, 2=other
}
parameters {
  vector<lower=0,upper=1>[2] p;
  vector<lower=days[censored]>[N_censored] days_imputed;
}
model {
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    }
  }
  // censored values now in separate loop
  for (i in 1:N_censored) {
    real P = p[color[censored[i]]];
    target += log((1-P)^(days_imputed[i]-1) * P);
  }
}
";

# ╔═╡ 7ab79039-dad1-546f-aece-0c7e29b8b418
stan_poisson = "
// poisson version
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  vector[N] days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0>[2] lambda;
}
model{
  lambda ~ exponential(10.0);
  adopted ~ poisson(lambda[color] .* days);
}
";

# ╔═╡ 074bf850-ba54-5fde-931a-7e49b1fd9342
# Set to true to fit the Stan models and compare them with the Turing results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 121ab304-a96e-538d-9c08-f3ff2d019a11
if compare_stan
	using CmdStan
end

# ╔═╡ e4837d4d-4866-5764-bbd3-8fd6dbc05ebb
if compare_stan
	begin
		res_cens_sim2 = compare_with_stan("censored_sim2", stan_censored, sim2, post_cens_sim2; seed = 123)
		res_cens = compare_with_stan("censored_real", stan_censored, cats_data, post_cens; seed = 123)
		res_imp_sim2 = compare_with_stan("imputation_sim2", stan_imputation, sim2, post_imp_sim2; seed = 123)
		res_imp2_sim2 = compare_with_stan("imputation2_sim2", stan_imputation2, with_censored(sim2), post_imp2_sim2; seed = 123)
		res_imp2 = compare_with_stan("imputation2_real", stan_imputation2, with_censored(cats_data), post_imp2;
			params = [:p], seed = 123)
		res_pois_sim2 = compare_with_stan("poisson_sim2", stan_poisson, sim2, post_pois_sim2; seed = 123)
		res_pois = compare_with_stan("poisson_real", stan_poisson, cats_data, post_pois; seed = 123)
		stan_comparison = vcat(res_cens_sim2.comparison, res_cens.comparison, res_imp_sim2.comparison,
			res_imp2_sim2.comparison, res_imp2.comparison, res_pois_sim2.comparison, res_pois.comparison;
			cols = :union)
	end
end

# ╔═╡ 4e3b2e28-0c41-5194-82c6-fe01f98ff730
if compare_stan
	# the largest |z| per model and the number of parameters compared
	combine(groupby(stan_comparison, :model), :z => (z -> maximum(abs, z)) => :max_abs_z,
		:parameters => length => :parameters)
end

# ╔═╡ 7caad0f4-e5f4-58a9-8628-4abc5efc7527
md"
The elapsed times of both runs, in seconds: `turing_s` is the Turing run (4 chains one after another; the first run of a model includes Julia's compilation of its code), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ a93d5599-2559-592e-a624-22564c5bb8de
if compare_stan
	stan_timing = DataFrame([res_cens_sim2.timing, res_cens.timing, res_imp_sim2.timing, res_imp2_sim2.timing,
		res_imp2.timing, res_pois_sim2.timing, res_pois.timing])
end

# ╔═╡ Cell order:
# ╠═eca988e8-79d4-588c-8f17-cece5c987968
# ╠═c2edf9c2-38a7-5404-a67e-96d8beb7c04a
# ╠═9795c476-97bf-5ed9-9182-976a5cd6ae29
# ╟─f9ab82d2-093a-5761-b115-6e7be28ae2b7
# ╟─dee39ceb-5a5b-58dc-bc4f-74cfcd58b375
# ╠═f9e30b0d-c75d-51bd-a0fe-59c570300d15
# ╟─a5748faf-fee7-5e67-a385-7484831d2a71
# ╠═77826ced-c132-52dd-a0ec-b1d235d24bfa
# ╠═6eb836a1-afed-5cb9-9c0f-fe49babf4955
# ╟─95833529-c373-5350-a655-4ddf7dc15b7f
# ╠═9a6dd45d-e7c4-54ae-ac43-d957ecda9fd6
# ╠═d476650a-71f8-5c52-9a37-bcb311e57c9e
# ╟─0fcfa216-884e-5e4c-a474-8d01dca3cd7b
# ╠═13e4d9cb-688f-51ce-8ed8-1602efc0eb03
# ╠═bded4037-bc91-57b1-9487-14a67de386a7
# ╠═786a41b7-3885-5f68-9bdc-1002c4a064c2
# ╟─ec7f176b-e992-5916-9aaf-7ee70364f96f
# ╠═a24c87e9-7877-559b-9c69-83b128680705
# ╠═f8065429-8bff-5eba-99f5-5e00fc99dec6
# ╟─1bb90904-3541-53e3-b7b6-2f5f05e6f7f6
# ╠═18aaaa9d-2322-5eee-ad8a-2cfaf79cc79c
# ╠═53ea3543-ff7e-54b9-b16f-c50d3b2fde7b
# ╟─5fa49b10-f83c-5302-a949-e65fe1296606
# ╟─9cac1d21-7509-57c4-a344-579a99f8808f
# ╠═1a56f3bb-f8c8-5210-8df8-db4cbf975733
# ╠═7dc0c207-240a-579e-b4e5-8caff526a08f
# ╟─eaac0ee7-ba50-562a-9e8b-2fb21d5188e1
# ╠═2d8cc5d8-208f-5fd8-b222-7103223be450
# ╟─8e255f46-47c0-5897-a3ba-df816cf3b76a
# ╟─f8ede95d-5dda-5aae-88b0-546b96be265e
# ╠═4ddf23c5-e34e-5476-aaec-126e1ca9d400
# ╠═f9096603-7df7-508e-8044-994c4f78de5c
# ╠═c305372a-694b-5673-ba5d-422af9069970
# ╠═7ab79039-dad1-546f-aece-0c7e29b8b418
# ╠═074bf850-ba54-5fde-931a-7e49b1fd9342
# ╠═121ab304-a96e-538d-9c08-f3ff2d019a11
# ╠═e4837d4d-4866-5764-bbd3-8fd6dbc05ebb
# ╠═4e3b2e28-0c41-5194-82c6-fe01f98ff730
# ╟─7caad0f4-e5f4-58a9-8628-4abc5efc7527
# ╠═a93d5599-2559-592e-a624-22564c5bb8de
