### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ a24a9732-28ba-4daa-ac25-6cc9497df9ba
using Pkg

# ╔═╡ a2579d59-9870-4242-9ce9-db21ea44a4fc
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ 077c9622-449b-4081-a842-d3a8f7190a5a
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflow, Turing
	using MCMCChains: Chains
end

# ╔═╡ a8497a36-2f43-493f-be80-a9d5923883b2
md" ## Chapter 12.3 - Diagnosing and fixing problems with fitting: failure modes and steps forward."

# ╔═╡ 9440fb3f-939a-426f-befa-fce6865aef82
md" ##### Set page layout for notebook."

# ╔═╡ 2cd63e68-c996-46e8-99e2-3b008ec54997
notebook_layout()

# ╔═╡ 0a90c060-a792-43ff-8bfd-2e67db636129
md"""
Section 12.3 of the book: simple examples of common computational failures, how the diagnostics reveal them, and how to fix them. The data are simulated here, as the book does not give them. Each Stan program of the CmdStan notebook is translated to a Turing.jl model and fitted with the same data; where Stan fails, the notes say how Turing behaves on the same model. The Stan programs are run in the comparison section at the end. Stan's pedantic warnings (stanc's `--warn-pedantic`) have no Turing counterpart; they are shown there as well.
"""


# ╔═╡ a50d553a-7ebe-4a24-b118-b91eeb06fe2b
md" ### Improper posterior: logistic regression with separation."

# ╔═╡ 3f8c844f-0fb3-42b5-a986-3c6fd906ffa1
begin
	x_sep = collect(range(-1, 1; length = 10))
	y_sep = Int.(x_sep .> 0)
	sep_data = (N = 10, M = 1, y = y_sep, x = reshape(x_sep, :, 1))
end;

# ╔═╡ d9d2e19d-78a8-4c70-a083-f8c0ecb1532d
md"""###### The Stan program without priors (`logit_noprior`):
```stan
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
}
model {
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
```
###### The Turing translation: Stan's `bernoulli_logit_glm(x, alpha, beta)` is the Bernoulli likelihood with logit ``\alpha + x\beta``; the missing priors are flat."""

# ╔═╡ 111bf178-4b5d-4975-b163-c1b685b62541
@model function logit_noprior(x, y)
	alpha ~ Flat()
	beta ~ filldist(Flat(), size(x, 2))
	eta = alpha .+ x * beta
	for i in eachindex(y)
		y[i] ~ BernoulliLogit(eta[i])
	end
end


# ╔═╡ 23d320bf-282a-4647-bb13-5c5dd0a9382f
begin
	chn_noprior = turing_sample(logit_noprior(sep_data.x, sep_data.y); rng = Xoshiro(1))
	post_noprior = posterior_df(chn_noprior)
	diagnostics(chn_noprior, ["alpha", "beta.1"])
end

# ╔═╡ dbaadfec-64b1-4b7e-9d21-af6438dedd15
md"""
Turing behaves as Stan does on this improper posterior: the chains drift off to huge values (here about ``10^{198}``; Stan, in the comparison section, ``10^{225}``), 3916 of the 4000 transitions hit the maximum tree depth and 84 end with a divergence (Stan: 3878 and 122), and ``\hat{R}`` is 3.8 (book: 40% divergent transitions, 60% at the maximum tree depth, ``\hat{R}`` almost 3). Turing finishes all chains and only warns about the divergent transitions; the numbers it produces mean nothing.
"""


# ╔═╡ 4bb44d87-f005-481f-aa71-2513a05da6ec
md"""###### The Stan program with proper priors (`logit_prior`), the same program with normal(0, 10) priors on `alpha` and `beta`:
```stan
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
```
###### The Turing translation: the prior is an argument of the model, so the same model serves the Cauchy priors further on."""

# ╔═╡ af6015fe-0a75-454b-b84d-664cda7ef897
@model function logit_prior(x, y, prior)       # prior: of alpha and of each beta
	alpha ~ prior
	beta ~ filldist(prior, size(x, 2))
	eta = alpha .+ x * beta
	for i in eachindex(y)
		y[i] ~ BernoulliLogit(eta[i])
	end
end


# ╔═╡ 39a593a4-da5c-4840-8350-5ef17820ff2a
begin
	chn_prior = turing_sample(logit_prior(sep_data.x, sep_data.y, Normal(0, 10)); rng = Xoshiro(1))
	post_prior = posterior_df(chn_prior)
	diagnostics(chn_prior, ["alpha", "beta.1"])
end

# ╔═╡ f2cdf39b-092e-47ff-8f21-8ff678b97eab
md" #### Figure 12.4: the data, and the draws of the improper and of the proper posterior. The draws of the improper posterior span hundreds of orders of magnitude; they are plotted as ``\text{sign}(x)\log_{10}(1 + |x|)``."

# ╔═╡ b419ebad-e430-4797-9fce-7f2d21dc6e9f
let
	slog(x) = sign(x) * log10(1 + abs(x))
	chain = repeat(1:4; inner = 1000)
	f = Figure(; size = (1100, 360))
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "y"); scatter!(ax, x_sep, y_sep; color = :black)
	ax = Axis(f[1, 2]; title = "no prior (improper)", xlabel = "sign × log10(1 + |alpha|)", ylabel = "sign × log10(1 + |beta|)")
	scatter!(ax, slog.(post_noprior.alpha), slog.(post_noprior[:, "beta.1"]); color = chain, colormap = :tab10, colorrange = (1, 10), markersize = 3)
	ax = Axis(f[1, 3]; title = "normal(0, 10) priors", xlabel = "alpha", ylabel = "beta")
	scatter!(ax, post_prior.alpha, post_prior[:, "beta.1"]; color = chain, colormap = :tab10, colorrange = (1, 10), markersize = 3)
	f
end

# ╔═╡ 1a62ad5c-df66-477b-ba5b-bedd164787dc
md" ### An unused parameter."

# ╔═╡ 674f1401-d8d8-4e76-b760-f7741b9d6a13
md"""###### The Stan program (`logit_gamma`): `logit_prior` with an extra parameter `gamma` that is not used in the model:
```stan
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
  real gamma;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
```
###### The Turing translation: `logit_prior` with a flat prior on the unused `gamma`."""

# ╔═╡ 51ae750f-d242-4562-bd9b-eba7a28c04cb
@model function logit_gamma(x, y)
	alpha ~ Normal(0, 10)
	beta ~ filldist(Normal(0, 10), size(x, 2))
	gamma ~ Flat()
	eta = alpha .+ x * beta
	for i in eachindex(y)
		y[i] ~ BernoulliLogit(eta[i])
	end
end


# ╔═╡ 70b42f6c-5fe8-4cad-a35d-d7d474b191d6
begin
	chn_gamma = turing_sample(logit_gamma(sep_data.x, sep_data.y); rng = Xoshiro(1))
	post_gamma = posterior_df(chn_gamma)
	diagnostics(chn_gamma, ["alpha", "beta.1", "gamma"])
end

# ╔═╡ 88df9ee4-ae54-430e-abd5-272119929ffb
md"""
As with Stan, `alpha` and `beta` look fine, while `gamma`, with a flat improper posterior, drifts (to about ``10^{19}``): ``\hat{R}`` 2.4, bulk-ESS 5, and 1140 of the 4000 transitions hit the maximum tree depth (Stan, in the comparison section: 1090; book: 42%).
"""


# ╔═╡ 701fe364-2bf7-41e3-8414-77a4c47351d2
md" #### Figure 12.5: traceplots of the unused parameter drifting to infinity."

# ╔═╡ 439437c8-15e2-4a21-a764-255368bd3818
let
	x = draws_matrix(chn_gamma, "gamma")
	f = Figure(; size = (900, 300))
	ax = Axis(f[1, 1]; xlabel = "Iteration", ylabel = "gamma")
	for c in 1:size(x, 2); lines!(ax, x[:, c]; label = "chain $c"); end
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 2e1bd918-de58-4ad2-9733-775c7ccd5d8d
md" ### Competing parameters: a constant column in the predictor matrix."

# ╔═╡ 70675568-4b3c-48fc-814c-139cdce8eb64
md" ###### The model is `logit_prior` (above), with the data matrix ``x`` and with ``x`` plus a column of ones."

# ╔═╡ 9dc8de8d-ec7e-48c6-99d1-06ec3190eab4
begin
	rng_sep = Xoshiro(123)
	x_c = randn(rng_sep, 100)
	y_c = Int.(rand(rng_sep, 100) .< logistic.(0.5 .+ x_c))
	t_one = @elapsed chn_one = turing_sample(logit_prior(reshape(x_c, :, 1), y_c, Normal(0, 10)); rng = Xoshiro(2))
	t_two = @elapsed chn_two = turing_sample(logit_prior(hcat(ones(100), x_c), y_c, Normal(0, 10)); rng = Xoshiro(2))
	post_one, post_two = posterior_df(chn_one), posterior_df(chn_two)
	(seconds_without = t_one, seconds_with_constant_column = t_two,
	 cor_alpha_beta1 = cor(post_two.alpha, post_two[:, "beta.1"]))
end

# ╔═╡ d3addb93-d411-4bc7-99fa-20caef69669e
diagnostics(chn_two, ["alpha", "beta.1", "beta.2"])

# ╔═╡ b6620b90-92ad-449c-ad7d-36e5a582c065
md" ###### The tree depth of the transitions without and with the constant column (number of leapfrog steps ``\approx 2^{\text{depth}}``):"

# ╔═╡ f6e5504d-4c90-4e67-a668-95952b5bf647
(without = sampler_summary(chn_one), with_constant_column = sampler_summary(chn_two))


# ╔═╡ 7c719bd5-3530-45ba-ae6b-d373e137ac75
md"
As in the book, the run is suspiciously slow (here 3.6 s against 0.2 s for the 4 chains; trees of about ``2^6`` steps against ``2^2``) while the diagnostics show nothing alarming (bulk-ESS about 1100). The correlation of `alpha` and `beta[1]` is -0.9995 (book: -0.999).
"


# ╔═╡ cf9bee72-b980-4b72-be6f-5b465893fdf2
md" #### Figure 12.6: alpha and beta[1] trade off against each other."

# ╔═╡ e1a0ab5e-cd17-4f2d-8137-cf2819ba06ec
let
	p = post_two
	f = Figure(; size = (900, 350))
	scatter!(Axis(f[1, 1]; xlabel = "alpha", ylabel = "beta[1]"), p.alpha, p[:, "beta.1"]; markersize = 3)
	scatter!(Axis(f[1, 2]; xlabel = "alpha + beta[1]", ylabel = "beta[2]"), p.alpha .+ p[:, "beta.1"], p[:, "beta.2"]; markersize = 3)
	f
end

# ╔═╡ 5451594d-bf6a-4195-95c6-dd1eb2891ee9
md" ### High posterior correlation: the Kilpisjärvi regression with uncentered year."

# ╔═╡ 1de58cb5-8310-40b0-9690-1ced4e19696b
kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';');

# ╔═╡ 3986612a-8079-40fc-86f1-b26c3392c7f7
md"""###### The Stan program (`linear_glm`):
```stan
data {
  int<lower=0> N;
  int<lower=0> M;
  vector[N] y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 100);
  beta ~ normal(0, 100);
  sigma ~ normal(0, 1);
  y ~ normal_id_glm(x, alpha, beta, sigma);
}
```
###### The Turing translation: `normal_id_glm(x, alpha, beta, sigma)` is the normal likelihood with mean ``\alpha + x\beta``; `sigma` is half-normal."""

# ╔═╡ a0e3b0e8-8847-42f0-9e41-33c797f74a5f
@model function linear_glm(x, y)
	alpha ~ Normal(0, 100)
	beta ~ filldist(Normal(0, 100), size(x, 2))
	sigma ~ truncated(Normal(0, 1); lower = 0)
	mu = alpha .+ x * beta
	for i in eachindex(y)
		y[i] ~ Normal(mu[i], sigma)
	end
end


# ╔═╡ 4bdd0a82-a2e9-4327-8896-8ddaf866bb01
begin
	yr = Float64.(kilpis.year)
	ky = kilpis[:, "temp.summer"]
	t_unc = @elapsed chn_unc = turing_sample(linear_glm(reshape(yr, :, 1), ky); rng = Xoshiro(3))
	t_cen = @elapsed chn_cen = turing_sample(linear_glm(reshape(yr .- mean(yr), :, 1), ky); rng = Xoshiro(3))
	post_unc, post_cen = posterior_df(chn_unc), posterior_df(chn_cen)
	vcat(insertcols!(diagnostics(chn_unc, ["alpha", "beta.1"]), 1, :x => "year"),
		insertcols!(diagnostics(chn_cen, ["alpha", "beta.1"]), 1, :x => "centered year"))
end

# ╔═╡ 3d75e903-2380-4705-b232-c14090dd2b04
(seconds_uncentered = t_unc, seconds_centered = t_cen,
 cor_uncentered = cor(post_unc.alpha, post_unc[:, "beta.1"]),
 cor_centered = cor(post_cen.alpha, post_cen[:, "beta.1"]))

# ╔═╡ 99a7284e-f829-4e92-bb50-40d5a929c4d6
md"
Turing adapts a diagonal metric by default, as Stan does, so it meets the same problem: with the year uncentered the intercept and slope are almost perfectly correlated (-0.99996), the trees are long, and the run takes 6.5 s against 0.2 s with the centered year, with a bulk-ESS of about 1130 against 3200 (book: 1.3 s against less than 0.05 s per chain, bulk-ESS 3 times bigger). Here 58 transitions hit the maximum tree depth; Stan's run with the year uncentered (comparison section) has 53, as the book reports. (A dense metric, `NUTS(1000, 0.8; metricT = DenseEuclideanMetric)` with AdvancedHMC.jl's metric, would learn the correlation, as Stan's `metric = dense_e`.)
"


# ╔═╡ 49731283-03ca-4b2a-8f73-9052a5f73b70
md" #### Figure 12.7: the correlation of intercept and slope with the year uncentered."

# ╔═╡ f099acec-c27a-4b71-a7b5-6d4569b0f9cf
let
	p = post_unc
	f = Figure(; size = (500, 400))
	scatter!(Axis(f[1, 1]; xlabel = "alpha", ylabel = "beta[1]"), p.alpha, p[:, "beta.1"]; markersize = 3)
	f
end

# ╔═╡ 2638d93e-fdb8-4abf-b50b-af6100c9ba67
md" ### Multimodal posterior: a ``t_4`` model for a mixture of two normals."

# ╔═╡ 118efd5f-1a7c-4124-b80f-c80501b2282d
md"""###### The Stan program (`t4`):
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
###### The Turing translation: Stan's `student_t(4, mu, 1)` is a ``t_4`` distribution shifted by `mu`."""

# ╔═╡ da4a10ef-ec14-4f7a-9e18-25a88c9f1edf
@model function t4(y)
	mu ~ Normal(0, 100)
	for i in eachindex(y)
		y[i] ~ LocationScale(mu, 1, TDist(4))
	end
end


# ╔═╡ 801307ff-d1e6-4020-9174-f227dc423763
begin
	rng_mm = Xoshiro(124)
	z_mm = rand(rng_mm, 100) .< 0.5
	e_mm = randn(rng_mm, 100)
	y_t5 = ifelse.(z_mm, -5, 5) .+ e_mm
	y_t3 = ifelse.(z_mm, -3, 3) .+ e_mm
	chn_t5 = turing_sample(t4(y_t5); rng = Xoshiro(4), init = InitFromUniform(-2.0, 2.0))
	chn_t5_8 = turing_sample(t4(y_t5); rng = Xoshiro(4), init = InitFromUniform(-2.0, 2.0), nchains = 8)
	chn_t3 = turing_sample(t4(y_t3); rng = Xoshiro(4), init = InitFromUniform(-2.0, 2.0))
	post_t5, post_t3 = posterior_df(chn_t5), posterior_df(chn_t3)
	vcat(insertcols!(diagnostics(chn_t5, ["mu"]), 1, :modes => "±5"), insertcols!(diagnostics(chn_t3, ["mu"]), 1, :modes => "±3"))
end


# ╔═╡ c664b082-0273-4e96-b16a-25d317ddb13a
md"
The scale of the ``t_4`` model is fixed at 1 here (the book's summary lists only ``\mu``); with a free scale the posterior puts ``\mu`` between the clusters with a large scale instead. The book reports for ``\pm 5``: ``\hat{R}`` 1.7, bulk-ESS 6, tail-ESS 163. Each chain lands in one mode; with 4 chains and equal chances, all four land in the same mode with probability ``2 \cdot 0.5^4 = 12.5\%``, and the multimodality would be missed. The chains here start as Stan's do, at a random point in (-2, 2) (`init = InitFromUniform(-2.0, 2.0)`). The posterior means per chain:
"

# ╔═╡ 460815cd-8c37-44cc-a2b1-405c9de1fda6
(modes_5 = vec(mean(draws_matrix(chn_t5, "mu"); dims = 1)), modes_3 = vec(mean(draws_matrix(chn_t3, "mu"); dims = 1)))

# ╔═╡ 858a56ee-dfe9-4521-8e00-5dae507c08d8
md"
In this run all four Turing chains for the ``\pm 5`` data ended in the mode near 4.5, so the diagnostics look perfect and the second mode is missed: the 12.5% case. (Stan's run with the same data, in the comparison section, has two chains in each mode, as the book's.) With these simulated data the two modes are not equally important: 53 of the 100 points are in the cluster at 5, and the log density at the mode near 4.5 is about 50 higher than at the mode near -4.2, so practically all posterior mass is in the first. For the ``\pm 3`` data the log density has a single mode, near 2 (a shoulder towards the cluster at -3); all chains agree. The log density at the two modes of the ``\pm 5`` data, and a run with 8 chains, which finds both modes:
"


# ╔═╡ b1530496-e5da-466a-9107-3e6cbe9bc19f
(log_density_at = [mu => logjoint(t4(y_t5), (mu = mu,)) for mu in (-4.2, 4.5)],
 chain_means_8_chains = vec(mean(draws_matrix(chn_t5_8, "mu"); dims = 1)))


# ╔═╡ e38e279f-be0d-4a95-a6ed-fa2b802850e8
md" #### Figures 12.8 and 12.9: histograms, traceplots and rank ECDF differences (for the ``\pm 5`` data the run with 8 chains)."

# ╔═╡ 46e6d3cc-4ea4-4775-9b51-a74017c3093c
function rank_ecdf_difference!(ax, x; prob = 0.95)
	n, m = size(x)
	r = reshape(tiedrank(vec(x)), n, m) ./ (n * m)
	zs = range(0, 1; length = 201)
	z, lo, hi = pit_ecdf_band(n; prob, K = 50)
	band!(ax, z, lo .- z, hi .- z; color = (:grey, 0.3))
	for c in 1:m
		e = [mean(r[:, c] .<= q) for q in zs]
		lines!(ax, zs, e .- zs; label = "chain $c")
	end
	ax
end;

# ╔═╡ a4fa6f22-ae3e-427b-8642-b87a0579d7e2
let
	f = Figure(; size = (1100, 650))
	for (i, (label, chn)) in enumerate([("modes at ±5, 8 chains", chn_t5_8), ("modes at ±3", chn_t3)])
		x = draws_matrix(chn, "mu")
		hist!(Axis(f[i, 1]; xlabel = "mu", title = label), vec(x); bins = 60)
		ax = Axis(f[i, 2]; xlabel = "Iteration", ylabel = "mu")
		for c in 1:size(x, 2); lines!(ax, x[:, c]; linewidth = 0.5); end
		rank_ecdf_difference!(Axis(f[i, 3]; xlabel = "Fractional rank", ylabel = "ECDF difference"), x)
	end
	f
end


# ╔═╡ ac21fc74-accc-439a-a9cd-14a16019437a
md"
The band is the 95% simultaneous band for the ECDF of independent uniform draws (`pit_ecdf_band`), a slight simplification of the band of Säilynoja, Bürkner and Vehtari (2022) for ranks across chains.
"

# ╔═╡ 8cd85a85-c629-4575-bb95-e5d0f062c798
md" ### Difficulties from distant initial values: Poisson regression with large predictor values."

# ╔═╡ 6b48f3aa-8a94-410f-a12d-442bc90b245a
md"""###### The Stan program (`poisson_glm`):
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
###### The Turing translation: `poisson_log_glm(x, alpha, beta)` is the Poisson likelihood with log rate ``\alpha + x\beta``, `LogPoisson` in Turing."""

# ╔═╡ f73dc258-a1db-499c-b217-c524c9f631b4
@model function poisson_glm(x, y)
	alpha ~ Normal(0, 10)
	beta ~ filldist(Normal(0, 10), size(x, 2))
	eta = alpha .+ x * beta
	for i in eachindex(y)
		y[i] ~ LogPoisson(eta[i])
	end
end


# ╔═╡ a7c756ce-587d-4918-841f-b98b6d80b641
begin
	rng_p = Xoshiro(125)
	x_p = 3000 .* rand(rng_p, 100) .- 1000
	y_p = rand.(rng_p, Poisson.(exp.(1 .+ 0.0005 .* x_p)))
	pois_data = (N = 100, y = y_p, x = reshape(x_p, :, 1))
	m_pois = poisson_glm(pois_data.x, y_p)
	chn_p_default = turing_sample(m_pois; rng = Xoshiro(6), init = InitFromUniform(-2.0, 2.0))
	chn_p_small = turing_sample(m_pois; rng = Xoshiro(6), init = InitFromUniform(-0.001, 0.001))
	chn_p_scaled = turing_sample(poisson_glm(pois_data.x ./ 1000, y_p); rng = Xoshiro(6))
	post_p_default, post_p_small, post_p_scaled = posterior_df.((chn_p_default, chn_p_small, chn_p_scaled))
	vcat(insertcols!(diagnostics(chn_p_default, ["alpha", "beta.1"]), 1, :run => "default inits"),
		insertcols!(diagnostics(chn_p_small, ["alpha", "beta.1"]), 1, :run => "inits in (-0.001, 0.001)"),
		insertcols!(diagnostics(chn_p_scaled, ["alpha", "beta.1"]), 1, :run => "x / 1000"))
end


# ╔═╡ 7da6526d-852b-4f6f-a55c-8689354f450c
md"
With ``x`` up to 2000, an initial ``\beta`` above about 0.35 or below about -0.7 makes ``\exp(\alpha + \beta x)`` overflow, and the log density is ``-\infty`` there. Stan rejects such an initial value and draws another, and Turing does the same. The runs here use Stan's initial values (`init = InitFromUniform(-2.0, 2.0)`). The book shows two of four chains stuck at their initial values. The per-chain means of ``\beta`` in the run with default initial values:
"


# ╔═╡ 543e026a-a219-4265-ba5d-4a4e2ecab1ef
(chain_means_beta = vec(mean(draws_matrix(chn_p_default, "beta.1"); dims = 1)), sampler = sampler_summary(chn_p_default))


# ╔═╡ fc193299-c83b-41b8-a265-3d351bf5b8ed
md"
Turing shows the failure of the book: chain 4 is stuck near its initial value (``\beta \approx -0.047``), with a step size of about ``10^{-19}`` and 1000 divergent transitions, while the other three reach the posterior (``\beta \approx 0.00055``), so ``\hat{R}`` is 1.54. Stan's run with the same data (comparison section) has 1412 transitions at the maximum tree depth and two of its chains away from the other two. Initial values drawn from (-0.001, 0.001), or ``x/1000``, fix it in both.
"


# ╔═╡ d0f85d78-dd45-4520-953b-a75d19983dbd
md" #### Figure 12.10: the data."

# ╔═╡ 7cb56dba-c379-4124-a116-ea49674283fa
let
	f = Figure(; size = (600, 330))
	scatter!(Axis(f[1, 1]; xlabel = "x", ylabel = "y"), x_p, y_p; color = :black, markersize = 6)
	f
end

# ╔═╡ 4d59ca44-7f64-40b0-8d16-4a5905b69a3f
md" ### Varying curvature: Cauchy priors and separation."

# ╔═╡ f151ac93-1a9d-4222-b1d6-ce35f5f3aad1
md"""###### The Stan program (`logit_cauchy`): `logit_prior` with Cauchy(0, 10) priors:
```stan
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
}
model {
  alpha ~ cauchy(0, 10);
  beta ~ cauchy(0, 10);
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
```
###### The Turing translation: `logit_prior` with `Cauchy(0, 10)` as the prior."""

# ╔═╡ 2b960506-3f42-4b07-a72c-b5794827d4e9
m_logit_cauchy = logit_prior(sep_data.x, sep_data.y, Cauchy(0, 10));

# ╔═╡ 763de4c3-2b40-4890-89f9-ef1cff3afa41
begin
	chn_cauchy = turing_sample(m_logit_cauchy; rng = Xoshiro(7))
	post_cauchy = posterior_df(chn_cauchy)
	diagnostics(chn_cauchy, ["alpha", "beta.1"])
end

# ╔═╡ a8870b5d-6674-4c6d-ae68-def644dc7125
md"
Turing finds the same thick tail as Stan: ``\beta`` up to about 3300, ``\hat{R}`` 1.04 and bulk-ESS 117 for ``\beta``, 1.10 and 35 for ``\alpha``, and 983 divergent transitions. The book reports ``\hat{R}`` near the threshold and low ESS.
"


# ╔═╡ d1af9127-9654-446c-894e-f5cddf3b3fce
md" #### Figure 12.11: draws of the thick-tailed posterior and their rank ECDF differences."

# ╔═╡ 02011e06-efd4-4192-bcd3-2732cd07cdc2
let
	p = post_cauchy
	f = Figure(; size = (1000, 380))
	scatter!(Axis(f[1, 1]; xlabel = "alpha", ylabel = "beta"), p.alpha, p[:, "beta.1"]; markersize = 3)
	rank_ecdf_difference!(Axis(f[1, 2]; xlabel = "Fractional rank of alpha", ylabel = "ECDF difference"), draws_matrix(chn_cauchy, "alpha"))
	f
end

# ╔═╡ 026df397-28a7-406d-8aa1-37ee52ca1133
md" ### The funnel: a hierarchical model for the Kilpisjärvi monthly temperatures."

# ╔═╡ 780f6eec-375d-4b31-ba29-4254262dc32b
md"
Each year is a group with three observations (June, July, August). The book uses 71 years; our data have the 62 years 1952-2013.
"

# ╔═╡ 6959822a-efd3-4678-b44f-b464a0f7df8d
begin
	months = ["temp.june", "temp.july", "temp.august"]
	K = nrow(kilpis)
	funnel_data = (N = 3K, K = K, x = repeat(1:K; inner = 3), y = vec(permutedims(Matrix(kilpis[:, months]))))
end;

# ╔═╡ feae3d5d-d12a-4430-bc2e-b66dd8e822b2
md"""###### The centered Stan program (`hier_centered`):
```stan
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] int<lower=1, upper=K> x;
  vector[N] y;
}
parameters {
  real mu0;
  real<lower=0> sigma0;
  vector[K] mu;
  real<lower=0> sigma;
}
model {
  mu0 ~ normal(10, 10);
  sigma0 ~ normal(0, 10);
  mu ~ normal(mu0, sigma0);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu[x], sigma);
}
```
###### The Turing translation, vectorized, and sampled with reverse-mode automatic differentiation (more than 60 parameters)."""

# ╔═╡ ccc50ad6-f983-46e3-8df2-2a7a807c2517
@model function hier_centered(x, y, K)
	mu0 ~ Normal(10, 10)
	sigma0 ~ truncated(Normal(0, 10); lower = 0)
	mu ~ filldist(Normal(mu0, sigma0), K)
	sigma ~ LogNormal(0, 0.5)
	y ~ MvNormal(mu[x], sigma^2 * I)
end


# ╔═╡ 8d239f64-c0a2-4d7d-b881-e29b7dc9e841
md"""###### The noncentered Stan program (`hier_noncentered`):
```stan
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] int<lower=1, upper=K> x;
  vector[N] y;
}
parameters {
  real mu0;
  real<lower=0> sigma0;
  vector[K] z;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] mu = mu0 + sigma0 * z;
}
model {
  mu0 ~ normal(10, 10);
  sigma0 ~ normal(0, 10);
  z ~ normal(0, 1);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu[x], sigma);
}
```
###### The Turing translation. The transformed parameters `mu` are added to the draws by `add_mu!`."""

# ╔═╡ ce48502a-b9ce-491a-81fd-08de7055e43d
begin
	@model function hier_noncentered(x, y, K)
		mu0 ~ Normal(10, 10)
		sigma0 ~ truncated(Normal(0, 10); lower = 0)
		z ~ filldist(Normal(0, 1), K)
		sigma ~ LogNormal(0, 0.5)
		mu = mu0 .+ sigma0 .* z
		y ~ MvNormal(mu[x], sigma^2 * I)
	end
	# Stan's transformed parameters mu, from the draws
	function add_mu!(post)
		for k in 1:K
			post[!, "mu.$k"] = post.mu0 .+ post.sigma0 .* post[!, "z.$k"]
		end
		post
	end
end;


# ╔═╡ 9f4453ef-403a-4b57-b395-e3aaa5851d83
begin
	hier_nuts(δ) = NUTS(1000, δ; adtype = AutoReverseDiff(; compile = true))
	m_hc = hier_centered(funnel_data.x, funnel_data.y, K)
	chn_fc = turing_sample(m_hc; rng = Xoshiro(8), sampler = hier_nuts(0.8))
	chn_fd = turing_sample(m_hc; rng = Xoshiro(8), sampler = hier_nuts(0.99))
	chn_fn = turing_sample(hier_noncentered(funnel_data.x, funnel_data.y, K); rng = Xoshiro(8), sampler = hier_nuts(0.8))
	post_fc, post_fd = posterior_df(chn_fc), posterior_df(chn_fd)
	post_fn = add_mu!(posterior_df(chn_fn))
	vcat(insertcols!(diagnostics(chn_fc, ["sigma0"]), 1, :run => "centered"),
		insertcols!(diagnostics(chn_fd, ["sigma0"]), 1, :run => "centered, δ = 0.99"),
		insertcols!(diagnostics(chn_fn, ["sigma0"]), 1, :run => "noncentered"))
end


# ╔═╡ 7adf95cb-c56c-455c-921b-6dc7194f5d75
md"
The book reports ``\hat{R}`` 1.17, 1.13 and 1.00, bulk-ESS 19, 28 and 1382 for the three runs, and 10% divergent transitions for the first. Here ``\hat{R}`` is 1.19, 1.11 and 1.00, bulk-ESS 18, 33 and 1285, with 136, 0 and 3 divergent transitions (Stan, in the comparison section: 0, 10 and 3). The centered run with default settings fails much as in the book; with a target acceptance rate of 0.99 there are no divergences to warn us, but its ESS is still more than an order of magnitude below that of the noncentered run, and neither centered run reaches the neck of the funnel: the 5% quantile of ``\sigma_0`` is 0.080 and 0.099 in the centered runs and 0.032 in the noncentered one. The second argument of `NUTS` is the target acceptance rate, Stan's `adapt_delta`.
"


# ╔═╡ ade3c780-31b3-4a3a-8ba5-3735fae0261f
md" #### Figure 12.12: draws of ``\mu_1`` and ``\log \sigma_0``, divergent transitions in red."

# ╔═╡ bb94c2f6-77ae-49b3-aed6-33536a452c26
let
	f = Figure(; size = (1100, 380))
	for (j, (label, r, p)) in enumerate([("Centered", chn_fc, post_fc), ("Centered, higher target acceptance", chn_fd, post_fd), ("Noncentered", chn_fn, post_fn)])
		ax = Axis(f[1, j]; title = label, xlabel = "μ₁", ylabel = j == 1 ? "log σ₀" : "")
		div = divergent_draws(r)
		ok = .!div
		scatter!(ax, p[ok, "mu.1"], log.(p.sigma0[ok]); markersize = 3, color = (:steelblue, 0.5))
		scatter!(ax, p[div, "mu.1"], log.(p.sigma0[div]); markersize = 7, color = :red, marker = :diamond)
		ylims!(ax, -9, 1)
	end
	f
end

# ╔═╡ 0632ef81-1eed-46bd-86f2-122d6edf3341
md" ### A scale parameter that is not constrained to be positive."

# ╔═╡ 5001fc1f-12a6-406c-91b9-932b2cd10608
md"""###### The Stan program (`sigma_unconstrained`); `sigma_constrained` is the same program with `real<lower=0> sigma;`:
```stan
data {
  int<lower=0> N;
  vector[N] y;
  matrix[N, 1] x;
}
parameters {
  real alpha;
  vector[1] beta;
  real sigma;
}
model {
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ normal(0, 1);
  y ~ normal_id_glm(x, alpha, beta, sigma);
}
```
###### The Turing translation: `sigma` gets a `Normal(0, 1)` prior without truncation in the first model. Distributions.jl's `Normal` throws an error for a negative scale, so the model rejects it itself with `@addlogprob! -Inf`, as Stan does."""

# ╔═╡ 039d3a29-b85a-444d-81e3-f19ab33dcce5
begin
	@model function sigma_unconstrained(x, y)
		alpha ~ Normal(0, 1)
		beta ~ filldist(Normal(0, 1), size(x, 2))
		sigma ~ Normal(0, 1)
		if sigma <= 0
			@addlogprob! -Inf
			return nothing
		end
		mu = alpha .+ x * beta
		for i in eachindex(y)
			y[i] ~ Normal(mu[i], sigma)
		end
	end
	@model function sigma_constrained(x, y)
		alpha ~ Normal(0, 1)
		beta ~ filldist(Normal(0, 1), size(x, 2))
		sigma ~ truncated(Normal(0, 1); lower = 0)
		mu = alpha .+ x * beta
		for i in eachindex(y)
			y[i] ~ Normal(mu[i], sigma)
		end
	end
end;


# ╔═╡ 6429c26f-1a6f-427f-b31f-a0b1b230183d
begin
	rng_s = Xoshiro(126)
	sig_data = (N = 8, y = 0.1 .* randn(rng_s, 8), x = reshape(randn(rng_s, 8), :, 1))
	chn_sig_bad = turing_sample(sigma_unconstrained(sig_data.x, sig_data.y); rng = Xoshiro(9), init = InitFromUniform(-2.0, 2.0))
	chn_sig_ok = turing_sample(sigma_constrained(sig_data.x, sig_data.y); rng = Xoshiro(9))
	post_sig_bad, post_sig_ok = posterior_df(chn_sig_bad), posterior_df(chn_sig_ok)
	vcat(insertcols!(diagnostics(chn_sig_bad, ["sigma"]), 1, :sigma => "unconstrained"),
		insertcols!(diagnostics(chn_sig_ok, ["sigma"]), 1, :sigma => "lower = 0"))
end


# ╔═╡ eecfb94d-df57-4c4d-a050-a1f7e539b481
md"
Without the constraint the sampler keeps proposing negative scales. Stan rejects them (the console of the run is full of informational messages about this); in Turing a step into ``\sigma < 0`` has log density ``-\infty`` and ends the trajectory as a divergent transition (2 here); the posterior is the same as with the constraint.
"


# ╔═╡ 6d4557d5-2fcc-473e-9b39-792801aa413a
md" ### High dimensions: random-walk Metropolis."

# ╔═╡ 6fe331d6-0e69-47f1-9152-fa85c53cb6d2
md"
For a ``d``-dimensional unit normal with jumps ``\text{normal}(0, (2.4/\sqrt{d})^2 I)`` the efficiency of Metropolis is about ``0.33/d``. A quick check with ``d = 10`` and ``d = 50``, 20,000 iterations, ESS of the first coordinate:
"

# ╔═╡ 510bc5ac-b268-4f76-a4c5-bfd72b7a7baa
let
	rng = Xoshiro(127)
	DataFrame(map([10, 50]) do d
		θ = zeros(d); s = 2.4 / sqrt(d)
		n = 20_000
		draws = zeros(n)
		for t in 1:n
			p = θ .+ s .* randn(rng, d)
			if log(rand(rng)) < (sum(abs2, θ) - sum(abs2, p)) / 2
				θ = p
			end
			draws[t] = θ[1]
		end
		(d = d, ess_per_iteration = ess_mean(draws[2001:end]) / (n - 2000), theory = 0.33 / d)
	end)
end

# ╔═╡ 34f5050e-59c8-4747-872c-38d5eacd9bb6
md" ### Mixture models: an unbounded likelihood."

# ╔═╡ a418a127-c487-43db-83b0-3a004b085781
md"
The log likelihood of a two-component normal mixture as ``\sigma_1 \to 0`` with ``\mu_1`` placed on a data point: it grows without bound.
"

# ╔═╡ 9abbc037-d361-4720-b8cc-526a6648dbff
let
	rng = Xoshiro(128)
	y = randn(rng, 50)
	ll(σ1) = sum(log.(0.5 .* pdf.(Normal(y[1], σ1), y) .+ 0.5 .* pdf.(Normal(0, 1), y)))
	DataFrame(sigma1 = [1, 0.1, 1e-3, 1e-6, 1e-12], log_likelihood = ll.([1, 0.1, 1e-3, 1e-6, 1e-12]))
end

# ╔═╡ b2f6a15e-ed9d-44ca-a7d2-cf2b387898e6
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl with the data and seeds of the CmdStan notebook, and the Turing posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it.

Where ``|z| < 0.1`` is not meaningful: `logit_noprior` (an improper posterior: both samplers drift off to ``10^{180}`` or more, the sds are infinite and `z` is 0 by accident), `gamma` of `logit_gamma` (improper, ``|z|`` 0.73; `alpha` and `beta` agree), `t4_modes_5` (bimodal: all four Turing chains are in the main mode near 4.5, two of Stan's four chains in the minor mode near -4.2, which has practically no posterior mass; ``z`` 1.0), `poisson_glm_default` (stuck chains in both runs; ``z`` of `beta.1` -57), and `beta.1` of `logit_cauchy` (``|z|`` 0.21, the mean of a thick tail that both runs explore badly). For the centered funnel, the largest ``|z|`` is 0.21 with default settings and 0.12 with a target of 0.99, both for `mu0`: these runs mix poorly (bulk-ESS of `sigma0` 18 and 33). All other comparisons, including the noncentered funnel and the unconstrained scale, agree within ``|z| < 0.1``; the table below the hierarchical models shows the largest ``|z|`` of their 62 group means."


# ╔═╡ c40afcdf-f834-4de3-8fe3-605950fd2c6d
stan_logit_noprior = "
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
}
model {
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
";

# ╔═╡ 93148b4a-a512-4c52-9f92-8c67e289ffde
stan_logit_prior = "
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
";

# ╔═╡ 5e9a8054-a601-4c12-a5e5-d6f52a2e26f3
stan_logit_gamma = "
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
  real gamma;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
";

# ╔═╡ f313b58d-00fb-4309-95ba-95978cac700a
stan_linear_glm = "
data {
  int<lower=0> N;
  int<lower=0> M;
  vector[N] y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 100);
  beta ~ normal(0, 100);
  sigma ~ normal(0, 1);
  y ~ normal_id_glm(x, alpha, beta, sigma);
}
";

# ╔═╡ 87848eee-9ef8-4795-b050-19565e32a1d0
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

# ╔═╡ a5dad4ac-1e01-4efd-9ae7-21a83b6d541c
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

# ╔═╡ 595b804f-bdf8-4db8-8e28-365840ed03c0
stan_logit_cauchy = "
data {
  int<lower=0> N;
  int<lower=0> M;
  array[N] int<lower=0, upper=1> y;
  matrix[N, M] x;
}
parameters {
  real alpha;
  vector[M] beta;
}
model {
  alpha ~ cauchy(0, 10);
  beta ~ cauchy(0, 10);
  y ~ bernoulli_logit_glm(x, alpha, beta);
}
";

# ╔═╡ 373f8e66-2b26-4501-b8c4-c0c1c87bae5c
stan_hier_centered = "
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] int<lower=1, upper=K> x;
  vector[N] y;
}
parameters {
  real mu0;
  real<lower=0> sigma0;
  vector[K] mu;
  real<lower=0> sigma;
}
model {
  mu0 ~ normal(10, 10);
  sigma0 ~ normal(0, 10);
  mu ~ normal(mu0, sigma0);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu[x], sigma);
}
";

# ╔═╡ 970e673a-1c28-4e14-9c86-43249f7131a4
stan_hier_noncentered = "
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] int<lower=1, upper=K> x;
  vector[N] y;
}
parameters {
  real mu0;
  real<lower=0> sigma0;
  vector[K] z;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] mu = mu0 + sigma0 * z;
}
model {
  mu0 ~ normal(10, 10);
  sigma0 ~ normal(0, 10);
  z ~ normal(0, 1);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu[x], sigma);
}
";

# ╔═╡ 1fd75af5-010b-4434-91df-03f4a1508e36
stan_sigma_unconstrained = "
data {
  int<lower=0> N;
  vector[N] y;
  matrix[N, 1] x;
}
parameters {
  real alpha;
  vector[1] beta;
  real sigma;
}
model {
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ normal(0, 1);
  y ~ normal_id_glm(x, alpha, beta, sigma);
}
";

# ╔═╡ 5d1ea4f7-ea76-4b6a-8a6c-f24e95f9f5c4
# Set to true to fit the Stan models and compare them with the Turing results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 15af1df4-b67b-46fb-8e13-ad0d178b69ca
if compare_stan
	using CmdStan
end

# ╔═╡ d53d9df6-4dd3-4e37-9b3a-2e58286f6fae
md" ###### Stan's pedantic warnings (stanc's `--warn-pedantic`, `stanc_warnings`) for the programs without priors, with an unused parameter, and with an unconstrained scale:"

# ╔═╡ 76cfb22a-1fd1-4724-95db-58b423f7078c
if compare_stan
	Base.Text(join([stanc_warnings(stan_logit_noprior), stanc_warnings(stan_logit_gamma), stanc_warnings(stan_sigma_unconstrained)], "\n"))
end

# ╔═╡ 9666c44f-388b-4874-ab23-02a1ba0331cb
md" ###### Improper posteriors: no priors (on Linux CmdStan may stop a chain of this run, hence `throw_on_error = false`), and the unused `gamma`."

# ╔═╡ fcdd5289-3351-4f68-a3e4-bc67e5300895
if compare_stan
	res_noprior = compare_with_stan("logit_noprior", stan_logit_noprior, sep_data, post_noprior; seed = 1, throw_on_error = false)
	res_noprior.comparison
end

# ╔═╡ b7f28dcc-522e-4b21-93ae-4b6dfe28ac3f
if compare_stan
	res_gamma = compare_with_stan("logit_gamma", stan_logit_gamma, sep_data, post_gamma; seed = 1)
	res_gamma.comparison
end

# ╔═╡ 22fcedee-e9f3-47de-a3b8-9b54608e8729
md" ###### The proper logistic regressions: separated data with normal(0, 10) priors, the data of the constant-column example without and with the column of ones, and Cauchy(0, 10) priors."

# ╔═╡ f3cde960-67d9-4a16-bc4b-a757ee49668e
if compare_stan
	res_prior = compare_with_stan("logit_prior", stan_logit_prior, sep_data, post_prior; seed = 1)
	res_prior.comparison
end

# ╔═╡ 63fbb27a-54a3-4c30-9753-fc04e6dbf6c5
if compare_stan
	res_one = compare_with_stan("logit_prior_one", stan_logit_prior, (N = 100, M = 1, y = y_c, x = reshape(x_c, :, 1)), post_one; seed = 2)
	res_one.comparison
end

# ╔═╡ 3f3d6352-0272-4fd8-bcb8-0020153b0ffe
if compare_stan
	res_two = compare_with_stan("logit_prior_two", stan_logit_prior, (N = 100, M = 2, y = y_c, x = hcat(ones(100), x_c)), post_two; seed = 2)
	res_two.comparison
end

# ╔═╡ 51ed421a-3cbc-4d65-a3fa-3e67c8f68f21
if compare_stan
	res_cauchy = compare_with_stan("logit_cauchy", stan_logit_cauchy, sep_data, post_cauchy; seed = 7)
	res_cauchy.comparison
end

# ╔═╡ 63e60f26-6c65-43ba-8788-b2dce06dc6f7
md" ###### The Kilpisjärvi regression with uncentered and centered year."

# ╔═╡ 160a0d6a-e836-48dd-9550-230d08bcb45a
if compare_stan
	res_unc = compare_with_stan("linear_glm_year", stan_linear_glm, (N = length(ky), M = 1, y = ky, x = reshape(yr, :, 1)), post_unc; seed = 3)
	res_unc.comparison
end

# ╔═╡ f952b00d-112b-4bd2-befe-4507e132a6ce
if compare_stan
	res_cen = compare_with_stan("linear_glm_centered", stan_linear_glm, (N = length(ky), M = 1, y = ky, x = reshape(yr .- mean(yr), :, 1)), post_cen; seed = 3)
	res_cen.comparison
end

# ╔═╡ 1a459236-e4c1-4eeb-acf9-360a32375614
md" ###### The bimodal ``t_4`` posteriors."

# ╔═╡ 0f98bd2d-5614-4b75-b8a1-8fefb9641de7
if compare_stan
	res_t5 = compare_with_stan("t4_modes_5", stan_t4, (N = 100, y = y_t5), post_t5; seed = 4)
	res_t5.comparison
end

# ╔═╡ e511aac0-c554-4240-9665-2cabc141e2e3
if compare_stan
	res_t3 = compare_with_stan("t4_modes_3", stan_t4, (N = 100, y = y_t3), post_t3; seed = 4)
	res_t3.comparison
end

# ╔═╡ 02b36fe8-84e4-4309-8b1f-8abe829b87a8
if compare_stan
	(stan_chain_means_5 = vec(mean(draws_matrix(res_t5.fit, "mu"); dims = 1)),
	 stan_chain_means_3 = vec(mean(draws_matrix(res_t3.fit, "mu"); dims = 1)))
end

# ╔═╡ 98a66879-7039-4e6c-985b-84fdcb48bf6f
md" ###### The Poisson regression with default initial values, initial values in (-0.001, 0.001) (`init = 0.001`), and ``x / 1000``."

# ╔═╡ e7d78cb9-9575-4b42-a1e3-9ce9d4e1a18e
if compare_stan
	res_p_default = compare_with_stan("poisson_glm_default", stan_poisson_glm, pois_data, post_p_default; seed = 6, throw_on_error = false)
	res_p_default.comparison
end

# ╔═╡ e61aeeac-eb70-4264-98c8-23300f53d530
if compare_stan
	vec(mean(draws_matrix(res_p_default.fit, "beta.1"); dims = 1))
end

# ╔═╡ 0ed72a71-dd6f-46d6-ae57-f8d88bff7900
if compare_stan
	res_p_small = compare_with_stan("poisson_glm_small_init", stan_poisson_glm, pois_data, post_p_small; seed = 6, init = 0.001)
	res_p_small.comparison
end

# ╔═╡ aa196a66-573c-4528-a185-65a032abcfdc
if compare_stan
	res_p_scaled = compare_with_stan("poisson_glm_scaled", stan_poisson_glm, merge(pois_data, (x = reshape(x_p ./ 1000, :, 1),)), post_p_scaled; seed = 6)
	res_p_scaled.comparison
end

# ╔═╡ eaba05b3-154c-4df6-b6f0-5ca2ba94f776
md" ###### The hierarchical model: centered with default settings and with `delta = 0.99`, and noncentered (``\mu_0``, ``\sigma_0``, ``\sigma`` and ``\mu_1, \ldots, \mu_{62}``; the table shows the largest ``|z|`` of the ``\mu_k``)."

# ╔═╡ 95a8fffd-0988-44a7-893e-ba0e19173d5e
if compare_stan
	res_fc = compare_with_stan("hier_centered", stan_hier_centered, funnel_data, post_fc; seed = 8)
	res_fd = compare_with_stan("hier_centered_delta", stan_hier_centered, funnel_data, post_fd; seed = 8, method = Sample(; delta = 0.99))
	res_fn = compare_with_stan("hier_noncentered", stan_hier_noncentered, funnel_data, post_fn; seed = 8, params = vcat(["mu0", "sigma0", "sigma"], ["mu.$k" for k in 1:K]))
	DataFrame(map([res_fc, res_fd, res_fn]) do res
		c = res.comparison
		hyper = filter(r -> r.parameters in ("mu0", "sigma0", "sigma"), c)
		(model = c.model[1], z_mu0 = hyper.z[hyper.parameters .== "mu0"][1], z_sigma0 = hyper.z[hyper.parameters .== "sigma0"][1],
		 z_sigma = hyper.z[hyper.parameters .== "sigma"][1], max_abs_z_mu = maximum(abs, c.z[startswith.(c.parameters, "mu.")]))
	end)
end

# ╔═╡ b2679227-1274-4092-b644-c523d989d13b
md" ###### The regression with an unconstrained and with a constrained scale."

# ╔═╡ 7ecf2fff-f7fa-42e3-b550-5f3941c078ca
if compare_stan
	res_sig_bad = compare_with_stan("sigma_unconstrained", stan_sigma_unconstrained, sig_data, post_sig_bad; seed = 9)
	res_sig_ok = compare_with_stan("sigma_constrained", replace(stan_sigma_unconstrained, "real sigma;" => "real<lower=0> sigma;"), sig_data, post_sig_ok; seed = 9)
	vcat(res_sig_bad.comparison, res_sig_ok.comparison)
end

# ╔═╡ 24d160e2-25ad-4e58-9523-1a9d8ad1814a
if compare_stan
	stan_comparison = vcat(res_noprior.comparison, res_gamma.comparison, res_prior.comparison, res_one.comparison,
		res_two.comparison, res_cauchy.comparison, res_unc.comparison, res_cen.comparison, res_t5.comparison,
		res_t3.comparison, res_p_default.comparison, res_p_small.comparison, res_p_scaled.comparison,
		res_fc.comparison, res_fd.comparison, res_fn.comparison, res_sig_bad.comparison, res_sig_ok.comparison; cols = :union)
end

# ╔═╡ 1e41d432-132d-4fd5-8303-ea577cb83fea
md" ###### Elapsed times in seconds: `turing_s` is the Turing run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 4c422535-4f01-4acf-9bdc-d9f6272ffe95
if compare_stan
	stan_timing = DataFrame([res.timing for res in (res_noprior, res_gamma, res_prior, res_one, res_two, res_cauchy,
		res_unc, res_cen, res_t5, res_t3, res_p_default, res_p_small, res_p_scaled, res_fc, res_fd, res_fn,
		res_sig_bad, res_sig_ok)])
end

# ╔═╡ Cell order:
# ╠═a24a9732-28ba-4daa-ac25-6cc9497df9ba
# ╠═a2579d59-9870-4242-9ce9-db21ea44a4fc
# ╠═077c9622-449b-4081-a842-d3a8f7190a5a
# ╟─a8497a36-2f43-493f-be80-a9d5923883b2
# ╟─9440fb3f-939a-426f-befa-fce6865aef82
# ╠═2cd63e68-c996-46e8-99e2-3b008ec54997
# ╟─0a90c060-a792-43ff-8bfd-2e67db636129
# ╟─a50d553a-7ebe-4a24-b118-b91eeb06fe2b
# ╠═3f8c844f-0fb3-42b5-a986-3c6fd906ffa1
# ╟─d9d2e19d-78a8-4c70-a083-f8c0ecb1532d
# ╠═111bf178-4b5d-4975-b163-c1b685b62541
# ╠═23d320bf-282a-4647-bb13-5c5dd0a9382f
# ╟─dbaadfec-64b1-4b7e-9d21-af6438dedd15
# ╟─4bb44d87-f005-481f-aa71-2513a05da6ec
# ╠═af6015fe-0a75-454b-b84d-664cda7ef897
# ╠═39a593a4-da5c-4840-8350-5ef17820ff2a
# ╟─f2cdf39b-092e-47ff-8f21-8ff678b97eab
# ╠═b419ebad-e430-4797-9fce-7f2d21dc6e9f
# ╟─1a62ad5c-df66-477b-ba5b-bedd164787dc
# ╟─674f1401-d8d8-4e76-b760-f7741b9d6a13
# ╠═51ae750f-d242-4562-bd9b-eba7a28c04cb
# ╠═70b42f6c-5fe8-4cad-a35d-d7d474b191d6
# ╟─88df9ee4-ae54-430e-abd5-272119929ffb
# ╟─701fe364-2bf7-41e3-8414-77a4c47351d2
# ╠═439437c8-15e2-4a21-a764-255368bd3818
# ╟─2e1bd918-de58-4ad2-9733-775c7ccd5d8d
# ╟─70675568-4b3c-48fc-814c-139cdce8eb64
# ╠═9dc8de8d-ec7e-48c6-99d1-06ec3190eab4
# ╠═d3addb93-d411-4bc7-99fa-20caef69669e
# ╟─b6620b90-92ad-449c-ad7d-36e5a582c065
# ╠═f6e5504d-4c90-4e67-a668-95952b5bf647
# ╟─7c719bd5-3530-45ba-ae6b-d373e137ac75
# ╟─cf9bee72-b980-4b72-be6f-5b465893fdf2
# ╠═e1a0ab5e-cd17-4f2d-8137-cf2819ba06ec
# ╟─5451594d-bf6a-4195-95c6-dd1eb2891ee9
# ╠═1de58cb5-8310-40b0-9690-1ced4e19696b
# ╟─3986612a-8079-40fc-86f1-b26c3392c7f7
# ╠═a0e3b0e8-8847-42f0-9e41-33c797f74a5f
# ╠═4bdd0a82-a2e9-4327-8896-8ddaf866bb01
# ╠═3d75e903-2380-4705-b232-c14090dd2b04
# ╟─99a7284e-f829-4e92-bb50-40d5a929c4d6
# ╟─49731283-03ca-4b2a-8f73-9052a5f73b70
# ╠═f099acec-c27a-4b71-a7b5-6d4569b0f9cf
# ╟─2638d93e-fdb8-4abf-b50b-af6100c9ba67
# ╟─118efd5f-1a7c-4124-b80f-c80501b2282d
# ╠═da4a10ef-ec14-4f7a-9e18-25a88c9f1edf
# ╠═801307ff-d1e6-4020-9174-f227dc423763
# ╟─c664b082-0273-4e96-b16a-25d317ddb13a
# ╠═460815cd-8c37-44cc-a2b1-405c9de1fda6
# ╟─858a56ee-dfe9-4521-8e00-5dae507c08d8
# ╠═b1530496-e5da-466a-9107-3e6cbe9bc19f
# ╟─e38e279f-be0d-4a95-a6ed-fa2b802850e8
# ╠═46e6d3cc-4ea4-4775-9b51-a74017c3093c
# ╠═a4fa6f22-ae3e-427b-8642-b87a0579d7e2
# ╟─ac21fc74-accc-439a-a9cd-14a16019437a
# ╟─8cd85a85-c629-4575-bb95-e5d0f062c798
# ╟─6b48f3aa-8a94-410f-a12d-442bc90b245a
# ╠═f73dc258-a1db-499c-b217-c524c9f631b4
# ╠═a7c756ce-587d-4918-841f-b98b6d80b641
# ╟─7da6526d-852b-4f6f-a55c-8689354f450c
# ╠═543e026a-a219-4265-ba5d-4a4e2ecab1ef
# ╟─fc193299-c83b-41b8-a265-3d351bf5b8ed
# ╟─d0f85d78-dd45-4520-953b-a75d19983dbd
# ╠═7cb56dba-c379-4124-a116-ea49674283fa
# ╟─4d59ca44-7f64-40b0-8d16-4a5905b69a3f
# ╟─f151ac93-1a9d-4222-b1d6-ce35f5f3aad1
# ╠═2b960506-3f42-4b07-a72c-b5794827d4e9
# ╠═763de4c3-2b40-4890-89f9-ef1cff3afa41
# ╟─a8870b5d-6674-4c6d-ae68-def644dc7125
# ╟─d1af9127-9654-446c-894e-f5cddf3b3fce
# ╠═02011e06-efd4-4192-bcd3-2732cd07cdc2
# ╟─026df397-28a7-406d-8aa1-37ee52ca1133
# ╟─780f6eec-375d-4b31-ba29-4254262dc32b
# ╠═6959822a-efd3-4678-b44f-b464a0f7df8d
# ╟─feae3d5d-d12a-4430-bc2e-b66dd8e822b2
# ╠═ccc50ad6-f983-46e3-8df2-2a7a807c2517
# ╟─8d239f64-c0a2-4d7d-b881-e29b7dc9e841
# ╠═ce48502a-b9ce-491a-81fd-08de7055e43d
# ╠═9f4453ef-403a-4b57-b395-e3aaa5851d83
# ╟─7adf95cb-c56c-455c-921b-6dc7194f5d75
# ╟─ade3c780-31b3-4a3a-8ba5-3735fae0261f
# ╠═bb94c2f6-77ae-49b3-aed6-33536a452c26
# ╟─0632ef81-1eed-46bd-86f2-122d6edf3341
# ╟─5001fc1f-12a6-406c-91b9-932b2cd10608
# ╠═039d3a29-b85a-444d-81e3-f19ab33dcce5
# ╠═6429c26f-1a6f-427f-b31f-a0b1b230183d
# ╟─eecfb94d-df57-4c4d-a050-a1f7e539b481
# ╟─6d4557d5-2fcc-473e-9b39-792801aa413a
# ╟─6fe331d6-0e69-47f1-9152-fa85c53cb6d2
# ╠═510bc5ac-b268-4f76-a4c5-bfd72b7a7baa
# ╟─34f5050e-59c8-4747-872c-38d5eacd9bb6
# ╟─a418a127-c487-43db-83b0-3a004b085781
# ╠═9abbc037-d361-4720-b8cc-526a6648dbff
# ╟─b2f6a15e-ed9d-44ca-a7d2-cf2b387898e6
# ╠═c40afcdf-f834-4de3-8fe3-605950fd2c6d
# ╠═93148b4a-a512-4c52-9f92-8c67e289ffde
# ╠═5e9a8054-a601-4c12-a5e5-d6f52a2e26f3
# ╠═f313b58d-00fb-4309-95ba-95978cac700a
# ╠═87848eee-9ef8-4795-b050-19565e32a1d0
# ╠═a5dad4ac-1e01-4efd-9ae7-21a83b6d541c
# ╠═595b804f-bdf8-4db8-8e28-365840ed03c0
# ╠═373f8e66-2b26-4501-b8c4-c0c1c87bae5c
# ╠═970e673a-1c28-4e14-9c86-43249f7131a4
# ╠═1fd75af5-010b-4434-91df-03f4a1508e36
# ╠═5d1ea4f7-ea76-4b6a-8a6c-f24e95f9f5c4
# ╠═15af1df4-b67b-46fb-8e13-ad0d178b69ca
# ╟─d53d9df6-4dd3-4e37-9b3a-2e58286f6fae
# ╠═76cfb22a-1fd1-4724-95db-58b423f7078c
# ╟─9666c44f-388b-4874-ab23-02a1ba0331cb
# ╠═fcdd5289-3351-4f68-a3e4-bc67e5300895
# ╠═b7f28dcc-522e-4b21-93ae-4b6dfe28ac3f
# ╟─22fcedee-e9f3-47de-a3b8-9b54608e8729
# ╠═f3cde960-67d9-4a16-bc4b-a757ee49668e
# ╠═63fbb27a-54a3-4c30-9753-fc04e6dbf6c5
# ╠═3f3d6352-0272-4fd8-bcb8-0020153b0ffe
# ╠═51ed421a-3cbc-4d65-a3fa-3e67c8f68f21
# ╟─63e60f26-6c65-43ba-8788-b2dce06dc6f7
# ╠═160a0d6a-e836-48dd-9550-230d08bcb45a
# ╠═f952b00d-112b-4bd2-befe-4507e132a6ce
# ╟─1a459236-e4c1-4eeb-acf9-360a32375614
# ╠═0f98bd2d-5614-4b75-b8a1-8fefb9641de7
# ╠═e511aac0-c554-4240-9665-2cabc141e2e3
# ╠═02b36fe8-84e4-4309-8b1f-8abe829b87a8
# ╟─98a66879-7039-4e6c-985b-84fdcb48bf6f
# ╠═e7d78cb9-9575-4b42-a1e3-9ce9d4e1a18e
# ╠═e61aeeac-eb70-4264-98c8-23300f53d530
# ╠═0ed72a71-dd6f-46d6-ae57-f8d88bff7900
# ╠═aa196a66-573c-4528-a185-65a032abcfdc
# ╟─eaba05b3-154c-4df6-b6f0-5ca2ba94f776
# ╠═95a8fffd-0988-44a7-893e-ba0e19173d5e
# ╟─b2679227-1274-4092-b644-c523d989d13b
# ╠═7ecf2fff-f7fa-42e3-b550-5f3941c078ca
# ╠═24d160e2-25ad-4e58-9523-1a9d8ad1814a
# ╟─1e41d432-132d-4fd5-8303-ea577cb83fea
# ╠═4c422535-4f01-4acf-9bdc-d9f6272ffe95
