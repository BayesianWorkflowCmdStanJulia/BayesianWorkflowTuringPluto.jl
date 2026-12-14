### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7e588cf8-8cac-4d89-ac07-3b27a4f9eb96
using Pkg

# ╔═╡ a9348245-af78-49fe-8ec1-c82577f2cfe0
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ ac492071-59bc-442c-a22e-d5d692d7c929
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflowTuringPlutoSupport
end

# ╔═╡ 8dd3fdc1-2d07-46a0-bd52-351d9b5b322e
md"## Getting started: a Bayesian Workflow model with Turing.jl

###### This project will translate the Stan models of the BayesianWorkflowCmdStanPluto notebooks to Turing.jl, notebook by notebook. The other notebooks are not there yet; this notebook shows the pattern they will follow, with the linear regression of `00-A first pass through the workflow`."

# ╔═╡ 37a857ee-9dd1-4982-a8e6-37a1ee6bf727
notebook_layout()

# ╔═╡ c2e8e015-468e-4aa0-a135-3e4e0341a477
md"
This notebook steps once through the workflow on simulated data: simulate data from a known model, check the priors by simulation, fit the model with Turing, check the computation, check the fit against the data, and estimate out-of-sample predictive performance with PSIS-LOO.
"

# ╔═╡ 64b11833-7ba4-48a5-ac8a-4f74abc7053e
md" #### Simulate data from a known model."

# ╔═╡ f28cda19-0dc0-47e3-b2f7-dab3f9e979bf
begin
	Random.seed!(1)
	N = 100
	x = randn(N)
	true_pars = (a = 1.0, b = 0.5, sigma = 0.8)
	y = true_pars.a .+ true_pars.b .* x .+ true_pars.sigma .* randn(N)
	df = DataFrame(; x, y)
end;

# ╔═╡ d9682bc2-f93d-4bd2-bd87-970df4fd3c80
md" #### Prior predictive check."

# ╔═╡ 49f9685e-941e-4a1a-9d6e-92fe7db7f9bb
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "100 regression lines drawn from the priors", xlabel = "x", ylabel = "y")
	xs = range(-3, 3; length = 2)
	for _ in 1:100
		a, b = rand(Normal(0, 2)), rand(Normal(0, 1))
		lines!(ax, xs, a .+ b .* xs; color = (:grey, 0.4))
	end
	scatter!(ax, df.x, df.y; color = :darkblue)
	f
end

# ╔═╡ 06aa8c01-21bb-460b-a091-d19bb2db2158
md"""#### The model.
###### The Stan model of the CmdStan notebook (`stan_linreg`):
```stan
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 2);
  b ~ normal(0, 1);
  sigma ~ exponential(1);
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
    y_rep[i] = normal_rng(a + b * x[i], sigma);
  }
}
```
###### The Turing translation: the `data` block becomes the arguments of the `@model` function and the `model` block its body. Turing takes the constraint `<lower=0>` from the support of the prior of `sigma`; Stan's `exponential(1)` (a rate) is `Exponential(1)` (a scale) here. The likelihood is a loop, one `~` per observation, so that `pointwise_loglik` gives the `log_lik` of the `generated quantities` block; `y_rep` is computed from the draws below."""

# ╔═╡ d15b3eb2-f889-4070-92b5-27f349a5f6fa
@model function linreg(x, y)
	a ~ Normal(0, 2)
	b ~ Normal(0, 1)
	sigma ~ Exponential(1)
	for i in eachindex(y)
		y[i] ~ Normal(a + b * x[i], sigma)
	end
end

# ╔═╡ 80e45ebf-dc9e-4d6c-9b02-7089aa7c54b5
begin
	m_linreg = linreg(df.x, df.y)
	chn_linreg = turing_sample(m_linreg; rng = Xoshiro(1))
end;

# ╔═╡ 36b98e1e-c1df-4a43-beb0-20627fff900f
md" #### Check the computation."

# ╔═╡ 7e2a5dd5-c510-4719-a0ff-ef2e24d53205
turing_summary(chn_linreg)

# ╔═╡ 3b5cc8dc-f9db-4a98-a60a-223ea676c48d
sampler_summary(chn_linreg)

# ╔═╡ cc31e76a-db07-4398-98f2-156129c5f592
post = posterior_df(chn_linreg);

# ╔═╡ c7756fd6-b20f-494d-91d9-28bc6481a002
trankplot(post, "b")

# ╔═╡ 970658b2-cf15-4605-8380-e0b798fde236
plot_chains(post, [:a, :b, :sigma])

# ╔═╡ ceea3163-5529-4af8-8f98-b47e6ed4a73c
md" #### Compare the estimates with the values used to simulate the data."

# ╔═╡ 20af0bfb-dad7-4a82-a29c-2380705d97e5
let
	ms = model_summary(post, [:a, :b, :sigma])
	ms.true_value = [true_pars.a, true_pars.b, true_pars.sigma]
	ms
end

# ╔═╡ d5fd70c3-d408-4f28-a8e1-3b5f1ca13c64
md" #### Posterior predictive check."

# ╔═╡ e7da86d7-0707-4021-b936-a33533443fc3
let
	rng = Xoshiro(2)
	# y_rep of the Stan program: one replicated data set per draw
	y_rep = [rand(rng, Normal(post.a[s] + post.b[s] * x[i], post.sigma[s])) for s in 1:nrow(post), i in 1:N]
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Density of y (black) and of 50 replicated data sets (grey)", xlabel = "y")
	for i in 1:50
		density!(ax, y_rep[i, :]; color = :transparent, strokecolor = (:grey, 0.4), strokewidth = 1)
	end
	density!(ax, df.y; color = :transparent, strokecolor = :black, strokewidth = 3)
	f
end

# ╔═╡ 670cbebc-d5c8-4b9e-a379-8b374c01522f
md" #### Estimate out-of-sample predictive performance with PSIS-LOO."

# ╔═╡ 9da23903-d851-4054-ac38-a94b8110ccd3
let
	log_lik = pointwise_loglik(m_linreg, chn_linreg)
	loo, loos, ks = psisloo(log_lik)
	(; elpd_loo = loo, pareto_k = pk_qualify(ks), waic = waic(log_lik).WAIC)
end

# ╔═╡ 230aa55a-7e41-48c5-8422-b08339a15687
md" ### Comparison with Stan.

###### The other notebooks will end like this: the Stan model of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 702d9148-fbf8-4659-b1e6-6dea32c35a94
stan_linreg = "
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 2);
  b ~ normal(0, 1);
  sigma ~ exponential(1);
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
    y_rep[i] = normal_rng(a + b * x[i], sigma);
  }
}";

# ╔═╡ dc21e0d8-4351-4f51-895f-f9a9927c9796
# Set to true to fit the Stan model and compare it with the Turing result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 6cda4a95-9f58-435e-9050-d3e6a1505416
if compare_stan
	using CmdStan
end

# ╔═╡ 3c758132-d4ee-4873-9947-e3ddbdc0a30f
if compare_stan
	begin
		data = (; N, x = df.x, y = df.y)
		res_linreg = compare_with_stan("linreg", stan_linreg, data, post; seed = 1)
		res_linreg.comparison
	end
end

# ╔═╡ c0583cb8-a883-46d6-a70c-f523779c3936
if compare_stan
	stan_timing = DataFrame([res_linreg.timing])
end

# ╔═╡ Cell order:
# ╠═7e588cf8-8cac-4d89-ac07-3b27a4f9eb96
# ╠═a9348245-af78-49fe-8ec1-c82577f2cfe0
# ╠═ac492071-59bc-442c-a22e-d5d692d7c929
# ╟─8dd3fdc1-2d07-46a0-bd52-351d9b5b322e
# ╠═37a857ee-9dd1-4982-a8e6-37a1ee6bf727
# ╟─c2e8e015-468e-4aa0-a135-3e4e0341a477
# ╟─64b11833-7ba4-48a5-ac8a-4f74abc7053e
# ╠═f28cda19-0dc0-47e3-b2f7-dab3f9e979bf
# ╟─d9682bc2-f93d-4bd2-bd87-970df4fd3c80
# ╠═49f9685e-941e-4a1a-9d6e-92fe7db7f9bb
# ╟─06aa8c01-21bb-460b-a091-d19bb2db2158
# ╠═d15b3eb2-f889-4070-92b5-27f349a5f6fa
# ╠═80e45ebf-dc9e-4d6c-9b02-7089aa7c54b5
# ╟─36b98e1e-c1df-4a43-beb0-20627fff900f
# ╠═7e2a5dd5-c510-4719-a0ff-ef2e24d53205
# ╠═3b5cc8dc-f9db-4a98-a60a-223ea676c48d
# ╠═cc31e76a-db07-4398-98f2-156129c5f592
# ╠═c7756fd6-b20f-494d-91d9-28bc6481a002
# ╠═970658b2-cf15-4605-8380-e0b798fde236
# ╟─ceea3163-5529-4af8-8f98-b47e6ed4a73c
# ╠═20af0bfb-dad7-4a82-a29c-2380705d97e5
# ╟─d5fd70c3-d408-4f28-a8e1-3b5f1ca13c64
# ╠═e7da86d7-0707-4021-b936-a33533443fc3
# ╟─670cbebc-d5c8-4b9e-a379-8b374c01522f
# ╠═9da23903-d851-4054-ac38-a94b8110ccd3
# ╟─230aa55a-7e41-48c5-8422-b08339a15687
# ╠═702d9148-fbf8-4659-b1e6-6dea32c35a94
# ╠═dc21e0d8-4351-4f51-895f-f9a9927c9796
# ╠═6cda4a95-9f58-435e-9050-d3e6a1505416
# ╠═3c758132-d4ee-4873-9947-e3ddbdc0a30f
# ╠═c0583cb8-a883-46d6-a70c-f523779c3936
