### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 73a65d66-ec37-4288-a981-fb4461e3daca
using Pkg

# ╔═╡ b5754d23-2d37-467d-ba50-66b156dc6382
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ 60fd0c0b-8981-4dcf-9e34-ff40a9b0bc12
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflowTuringPlutoSupport
end

# ╔═╡ 15a333e6-17c7-4899-ba50-d744bf8d1c15
md" ## Chapter 29.4 - Sampling problems with latent variables, no vehicles in the park: non-centered parameterizations."

# ╔═╡ fdcb359d-8ad7-4b0c-aefa-b2c5680b775e
md" ##### Set page layout for notebook."

# ╔═╡ ddf9ef31-9f48-495f-bfc8-d28f7649bf3e
notebook_layout()

# ╔═╡ 8f189ab6-94c2-412e-993f-3fffc57067be
md"""
The Bayesian item-response model, sampled with Turing.jl, with short runs (about 200 warmup and 200 sampling iterations, as in the book): the non-centered parameterization mixes poorly, first because the intercepts are not identified, and with sum-to-zero constraints because the likelihood for each item is strong.
"""


# ╔═╡ 9b7511c1-80a9-44ce-a536-ca5284ea6d40
begin
	park = CSV.read(bw_datadir("park", "park.csv"), DataFrame)
	item_names = [match(r"^\((\d+),'([^']*)'", l)[2] for l in readlines(bw_datadir("park", "park.txt"))]
	N = nrow(park)
	respondent_ids = sort(unique(park.submission_id))
	J = length(respondent_ids)
	K = length(item_names)
	respondent = Int.(indexin(park.submission_id, respondent_ids))
	item = park.question_id
	y = park.answer
	n_responses = [count(==(j), respondent) for j in 1:J]
	data_park = DataFrame(; y, respondent, item, male_name = park.male, white_name = park.white,
		n_responses_full = n_responses[respondent], n_skipped_full = K .- n_responses[respondent])
	(; N, J, K, all_27_answered = round(mean(n_responses .== K); digits = 2), fewest = minimum(n_responses), mean_y = round(mean(y); digits = 2))
end

# ╔═╡ bee05bf1-d474-4f52-82fd-bc7feae81c0d
park_data = (; N, J, K, L = 3, y, respondent, item,
	X = Float64.(Matrix(data_park[:, [:male_name, :white_name, :n_skipped_full]])));

# ╔═╡ b4c25f60-39bf-4266-8b8b-379885a4d3d4
# posterior summary of a table of draws (chains stacked), with the columns of CmdStan's summary
function summary_park(post, names; nchains = 4)
	n = nrow(post) ÷ nchains
	DataFrame(map(names) do p
		s = draws_summary(reshape(post[!, p], n, nchains))
		(name = p, Mean = round(s.mean; sigdigits = 3), StdDev = round(s.sd; sigdigits = 2), R_hat = round(s.rhat; digits = 2),
			ESS_bulk = round(Int, s.ess_bulk), ESS_tail = round(Int, s.ess_tail))
	end)
end;


# ╔═╡ 5c8f2d83-dd08-4f05-ad6c-b258e825caa4
md"""
###### Stan's `sum_to_zero_vector[K]` is a vector of ``K - 1`` free parameters ``x`` mapped to ``K`` values ``a = Hx`` that sum to zero, with ``H`` the ``K \times (K - 1)`` Helmert matrix (orthonormal columns that sum to zero, as Stan's isometric transform; any such basis gives the same distribution of ``a``). With ``J = 2409`` respondents ``H`` is not formed: `sum_to_zero` computes ``Hx`` and `sum_to_zero_adjoint` computes ``H^T g`` (for the gradient) in ``O(K)`` operations. The transform has a constant Jacobian, and ``\sum a_i^2 = \sum x_i^2``.
"""


# ╔═╡ 7ad2fa65-cfd2-4b89-af08-6bdb9da491f9
let x = randn(Xoshiro(1), 9), a = sum_to_zero(x), g = randn(Xoshiro(2), 10)
	(sum_a = sum(a), norm_a_minus_norm_x = norm(a) - norm(x), adjoint_check = dot(g, a) - dot(sum_to_zero_adjoint(g), x))
end

# ╔═╡ 5a8d122c-2b7e-4915-bc33-83d25c9fe4ba
md" #### Non-centered parameterization"

# ╔═╡ 0ce4a620-f696-492b-985e-1cc6bd30cd8f
md"""
###### The first Stan model (`stan_park_1`): the varying intercepts with a `multiplier`, i.e. sampled as ``a = \sigma x`` with ``x \sim \text{normal}(0, 1)``.
###### The Turing translation (second cell below) samples the standard normal ``z`` (`z_respondent`, `z_item`), with ``a = \sigma z``; `park_post` (below) adds `a_respondent` and `a_item` to the draws. Stan's `bernoulli_logit_glm(X, alpha, b)` is the Bernoulli log likelihood with logit ``\alpha + Xb`` (`park_loglik`, next cell); `a` has no prior (`Flat()`), as in the Stan program.
```stan
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  vector<multiplier=sigma_respondent>[J] a_respondent;
  vector<multiplier=sigma_item>[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
```
"""


# ╔═╡ 412fec50-a69d-42f6-b00a-1b34654d2fb9
begin
	using BayesianWorkflowTuringPlutoSupport: ReverseDiff
	using BayesianWorkflowTuringPlutoSupport.ReverseDiff: TrackedArray, TrackedReal
	# the log likelihood: Stan's bernoulli_logit_glm(X, alpha, b) with alpha = a + a_respondent + a_item
	function park_loglik(a, b, a_respondent, a_item, d)
		eta = a .+ a_respondent[d.respondent] .+ a_item[d.item] .+ d.X * b
		sum(d.y .* eta .- log1pexp.(eta))
	end
	# its gradient, in one loop over the answers
	function park_loglik_grad(a, b, a_respondent, a_item, d)
		g_a, g_b, g_r, g_i = 0.0, zeros(length(b)), zeros(length(a_respondent)), zeros(length(a_item))
		@inbounds for n in eachindex(d.y)
			r, i = d.respondent[n], d.item[n]
			η = a + a_respondent[r] + a_item[i]
			for l in eachindex(b)
				η += d.X[n, l] * b[l]
			end
			g = d.y[n] - logistic(η)
			g_a += g; g_r[r] += g; g_i[i] += g
			for l in eachindex(b)
				g_b[l] += d.X[n, l] * g
			end
		end
		g_a, g_b, g_r, g_i
	end
	park_loglik(a::TrackedReal, b::TrackedArray, a_respondent::TrackedArray, a_item::TrackedArray, d) =
		ReverseDiff.track(park_loglik, a, b, a_respondent, a_item, d)
	BayesianWorkflowTuringPlutoSupport.ReverseDiff.@grad function park_loglik(a, b, a_respondent, a_item, d)
		# read the current values in both passes: a compiled tape is used for every draw
		vals() = ReverseDiff.value.((a, b, a_respondent, a_item))
		back(Δ) = (map(g -> Δ * g, park_loglik_grad(vals()..., d))..., nothing)
		park_loglik(vals()..., d), back
	end
	# the gradient of `sum_to_zero` is `sum_to_zero_adjoint`
	stz(x) = sum_to_zero(x)
	stz(x::TrackedArray) = ReverseDiff.track(stz, x)
	BayesianWorkflowTuringPlutoSupport.ReverseDiff.@grad stz(x) =
		sum_to_zero(ReverseDiff.value(x)), Δ -> (sum_to_zero_adjoint(Δ),)
	nuts_park(warmup) = NUTS(warmup, 0.8; max_depth = 8, adtype = AutoReverseDiff(; compile = true))
end;


# ╔═╡ 0e19f8a2-34bc-44ab-aeff-45c968ce538b
md"""
###### With ``N = 51953`` answers and 2442 (or 2444) parameters the models are sampled with ReverseDiff (a compiled tape). Two functions get their own gradient rule (`ReverseDiff.@grad`): `park_loglik`, the log likelihood (one loop over the answers instead of a tape of all its operations), and `stz`, which is `sum_to_zero` with `sum_to_zero_adjoint` as its gradient. The priors and transformations are differentiated automatically. The gradient is checked against ForwardDiff, which does not use these rules, below.
"""


# ╔═╡ 40c0bc69-2c7a-4b03-b481-1d3a4597a4f2
begin
	@model function park_1(d)
		a ~ Flat()
		b ~ filldist(Normal(0, 1), size(d.X, 2))
		sigma_respondent ~ truncated(Normal(0, 3); lower = 0)
		sigma_item ~ truncated(Normal(0, 3); lower = 0)
		z_respondent ~ filldist(Normal(0, 1), d.J)
		z_item ~ filldist(Normal(0, 1), d.K)
		a_respondent = sigma_respondent .* z_respondent
		a_item = sigma_item .* z_item
		@addlogprob! park_loglik(a, b, a_respondent, a_item, d)
	end
	m_park_1 = park_1(park_data)
end;


# ╔═╡ 92433522-db22-4603-9aff-f038ddd75082
md" ###### The gradient with these rules against ForwardDiff at a random point, for the first model (largest differences of the log density and of the gradient), and the time per gradient in ms:"


# ╔═╡ f14748eb-6586-4090-a622-36e3b91ca3f8
begin
	function gradient_check(model)
		DP = Turing.DynamicPPL
		LDP = DP.LogDensityProblems
		ℓ(adtype) = DP.LogDensityFunction(model, DP.getlogjoint_internal, DP.LinkAll(); adtype)
		ℓ_rd, ℓ_fd = ℓ(AutoReverseDiff(; compile = true)), ℓ(AutoForwardDiff())
		x = 0.3 .* randn(Xoshiro(1), LDP.dimension(ℓ_rd))
		(lp, G), (lp_fd, G_fd) = LDP.logdensity_and_gradient(ℓ_rd, x), LDP.logdensity_and_gradient(ℓ_fd, x)
		ms = 1000 * @elapsed for _ in 1:20; LDP.logdensity_and_gradient(ℓ_rd, x); end
		(diff_logdensity = abs(lp - lp_fd), max_rel_diff_gradient = maximum(abs, G .- G_fd) / maximum(abs, G_fd), ms_per_gradient = round(ms / 20; digits = 2))
	end
	gradient_check(m_park_1)
end


# ╔═╡ 357931b1-289f-4fbf-9541-907018f1939c
md"""
###### Sampling. Stan's `init = 0.1` (uniform(-0.1, 0.1) on the unconstrained scale) is `InitFromUniform(-0.1, 0.1)`, and `NUTS(200, 0.8)` has 200 warmup iterations, with Stan's warmup scheme. As in Stan the warmup starts with a unit metric; for this posterior (standard deviations from 0.003 for `b[3]` to more than 1 for some respondent intercepts) its first stage would use trees of depth 10, more than 1000 gradients per iteration. After the warmup the trees have a depth of 6 or 7, so `max_depth = 8` keeps the first stage short without restricting the sampling. `park_post` adds the varying intercepts to the draws, with Stan's names.
"""


# ╔═╡ 86954fbe-ca47-4793-b193-058a81c89200
# the draws with Stan's names, with the varying intercepts a_respondent and a_item
function park_post(chn)
	p = posterior_df(chn)
	post = select(p, :a, r"^b\.", :sigma_respondent, :sigma_item)
	cols(prefix) = Matrix(p[:, Regex("^" * prefix * "\\.")])
	named(A, prefix) = DataFrame(A, ["$prefix.$j" for j in axes(A, 2)])
	stz_rows(X) = permutedims(reduce(hcat, sum_to_zero.(eachrow(X))))
	if "z_respondent.1" in names(p)                          # park_1
		Z_r, Z_i = cols("z_respondent"), cols("z_item")
	else                                                     # park_2
		Z_r, Z_i = stz_rows(cols("x_respondent")), stz_rows(cols("x_item"))
	end
	post = hcat(post, named(Z_r, "z_respondent"), named(Z_i, "z_item"),
		named(p.sigma_respondent .* Z_r, "a_respondent"), named(p.sigma_item .* Z_i, "a_item"))
	metadata!(post, "turing_elapsed", turing_elapsed(chn); style = :note)
end;


# ╔═╡ 96340a4b-0057-4fda-aa1a-c942c5ebd1a3
begin
	chn_1 = turing_sample(m_park_1; ndraws = 200, rng = Xoshiro(1), init = InitFromUniform(-0.1, 0.1), sampler = nuts_park(200))
	post_1 = park_post(chn_1)
	(seconds = round(turing_elapsed(chn_1)),)
end


# ╔═╡ 22725aa2-3436-43df-8e75-90fbe6ededa6
sampler_summary(chn_1)


# ╔═╡ 4bde24eb-3038-4efd-a8f6-b47561ffeaf4
summary_park(post_1, ["a", "b.1", "b.2", "b.3", "sigma_respondent", "sigma_item", "a_item.1", "a_item.2", "a_item.3", "a_item.4", "a_respondent.1", "a_respondent.2", "a_respondent.3"])

# ╔═╡ 8f080973-4d53-4c54-b305-49ef13bcc706
md"
Book: a -2.8 (0.43), ``\hat{R}`` 1.09, bulk ESS 49; a_item[1] 8.56 (0.49), ``\hat{R}`` 1.08, ESS 66; high ESS for the respondent intercepts. Turing shows the same problem: ``a`` and the item intercepts mix poorly (``\hat{R}`` about 1.05, ESS about 50 to 80), the respondent intercepts and ``b`` mix well. With 200 draws per chain where ``a`` is not identified, the posterior means of ``a`` and the item intercepts depend on the run (compare with Stan's in the comparison section).
"


# ╔═╡ ea6abf59-b3d6-4c29-842f-2dc264870f2c
let
	f = Figure(; size = (1000, 380))
	n = nrow(post_1) ÷ 4
	ax1 = Axis(f[1, 1]; title = "a) trace of a", xlabel = "Iteration", ylabel = "a")
	for c in 1:4
		lines!(ax1, 1:n, post_1.a[(c - 1) * n .+ (1:n)]; label = "chain $c")
	end
	ax2 = Axis(f[1, 2]; title = "b) draws of a and sum(a_item)", xlabel = "a", ylabel = "sum(a_item)")
	scatter!(ax2, post_1.a, vec(sum(Matrix(post_1[:, ["a_item.$k" for k in 1:K]]); dims = 2)); color = (:black, 0.4), markersize = 4)
	f
end

# ╔═╡ c1e53c07-3ee7-4dd0-8bb7-32ac2e0057b8
md"
Figure 29.3: (a) the high autocorrelation of ``a``, and (b) its strong correlation with the sum of the item intercepts: ``a``, `a_respondent` and `a_item` all shift the total intercept, so they are not well identified separately.
"

# ╔═╡ 9c29ed64-ce97-40fa-bb8a-300df673ff56
md" #### Sum-to-zero constraint"

# ╔═╡ d4209b1d-512b-40d3-ac54-84ae727f3e73
md"""
###### The second Stan model (`stan_park_2`): sum-to-zero constraints, non-centered with explicit latent values `z_respondent` and `z_item`. ###### The Turing translation (cell below): ``z = Hx``, and `z ~ std_normal()` on all elements is a standard normal prior for ``x`` (``\sum z_i^2 = \sum x_i^2``); ``a = \sigma z``.
```stan
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  sum_to_zero_vector[J] z_respondent;
  sum_to_zero_vector[K] z_item;
}
transformed parameters {
  vector[J] a_respondent = z_respondent * sigma_respondent;
  vector[K] a_item = z_item * sigma_item;
}
model {
  z_respondent ~ std_normal();
  z_item ~ std_normal();
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
```
"""


# ╔═╡ f3974f95-9811-4dd8-b9b4-f901944cfcdd
begin
	@model function park_2(d)
		a ~ Flat()
		b ~ filldist(Normal(0, 1), size(d.X, 2))
		sigma_respondent ~ truncated(Normal(0, 3); lower = 0)
		sigma_item ~ truncated(Normal(0, 3); lower = 0)
		x_respondent ~ filldist(Normal(0, 1), d.J - 1)
		x_item ~ filldist(Normal(0, 1), d.K - 1)
		a_respondent = sigma_respondent .* stz(x_respondent)
		a_item = sigma_item .* stz(x_item)
		@addlogprob! park_loglik(a, b, a_respondent, a_item, d)
	end
	m_park_2 = park_2(park_data)
	gradient_check(m_park_2)
end


# ╔═╡ baf98923-c713-4bed-9b44-f2a229fc5266
begin
	chn_2 = turing_sample(m_park_2; ndraws = 200, rng = Xoshiro(1), init = InitFromUniform(-0.1, 0.1), sampler = nuts_park(200))
	post_2 = park_post(chn_2)
	(seconds = round(turing_elapsed(chn_2)),)
end


# ╔═╡ 9fd856d4-ee25-4af8-9e88-b28bab4376af
sampler_summary(chn_2)


# ╔═╡ 01127355-c5e6-40f5-93fc-e0919eebdee7
summary_park(post_2, ["a", "b.1", "b.2", "b.3", "sigma_respondent", "sigma_item", "z_item.1", "z_item.2", "z_item.3"])

# ╔═╡ 9ee19b2d-ba2c-4523-9aa7-af0af018b2a5
md"
Book: a -2.6 (0.06), ``\hat{R}`` 1.01; sigma_item 2.5 (0.37), ``\hat{R}`` 1.14, bulk ESS 28; z_item[1] 3.47 (0.52), ``\hat{R}`` 1.14, ESS 29. The book's model has a fourth predictor (its summaries show `b[4]`; the book's code has three), so its ``a`` differs from the -2.4 here. Its `z_item` values depend on the order of the items.
"

# ╔═╡ be292e03-5ee9-4e49-b5f1-55d4016e03a5
let
	f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; title = "a)", xlabel = "a_item[1]", ylabel = "sigma_item")
	scatter!(ax1, post_2[:, "a_item.1"], post_2.sigma_item; color = (:black, 0.4), markersize = 4)
	ax2 = Axis(f[1, 2]; title = "b)", xlabel = "z_item[1]", ylabel = "log(sigma_item)")
	scatter!(ax2, post_2[:, "z_item.1"], log.(post_2.sigma_item); color = (:black, 0.4), markersize = 4)
	f
end

# ╔═╡ adf999c3-1b94-4692-b2b3-1fefad95bd35
md"
Figure 29.4: (a) no sign of a funnel for a_item[1] and sigma_item, but (b) the sampled parameters z_item[1] and log(sigma_item) are strongly correlated: with many observations per item the likelihood is strong, and the centered parameterization is a better choice.
"

# ╔═╡ 2eb2b90f-cc83-4acc-96f4-aec237432d33
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl (200 warmup and 200 sampling iterations, `init = 0.1`, seed 1, as there), and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it. The comparison covers ``a``, ``b``, the standard deviations, the item intercepts (and `z_item`); the 2409 respondent intercepts are summarized separately. With 200 draws per chain and poorly mixing parameters, the Monte Carlo error of the means is large: for the first model, where ``a`` and the item intercepts are not identified separately, the two runs need not agree for those (the largest ``|z|`` is 0.05 in this run; 0.13 for the second model)."

# ╔═╡ 9ce0b01c-a300-4330-b2e9-e4d39fc418f5
stan_park_1 = "
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  vector<multiplier=sigma_respondent>[J] a_respondent;
  vector<multiplier=sigma_item>[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ b1236a70-acb0-4b59-861a-fdb3c8fc732e
stan_park_2 = "
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  sum_to_zero_vector[J] z_respondent;
  sum_to_zero_vector[K] z_item;
}
transformed parameters {
  vector[J] a_respondent = z_respondent * sigma_respondent;
  vector[K] a_item = z_item * sigma_item;
}
model {
  z_respondent ~ std_normal();
  z_item ~ std_normal();
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ 62f92fae-f90b-4602-bf66-4071934cfb89
# Set to true to fit the Stan models and compare them with the Turing results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 56d7a6fe-fb86-4b53-846d-ef85eb9b931e
if compare_stan
	using CmdStan
end

# ╔═╡ 42e93d6f-ea1f-4f66-877e-9f317318aeb8
if compare_stan
	res_1 = compare_with_stan("park_1", stan_park_1, park_data, post_1;
		method = Sample(; num_warmup = 200, num_samples = 200), seed = 1, init = 0.1,
		params = [:a, :b, :sigma_respondent, :sigma_item, :a_item])
	res_1.comparison
end

# ╔═╡ 0bc01c19-d4d2-4602-aba9-5bc6b9e93fbc
if compare_stan
	res_2 = compare_with_stan("park_2", stan_park_2, park_data, post_2;
		method = Sample(; num_warmup = 200, num_samples = 200), seed = 1, init = 0.1,
		params = [:a, :b, :sigma_respondent, :sigma_item, :z_item, :a_item])
	res_2.comparison
end

# ╔═╡ 38df4668-dba5-48af-8728-8e60c4ec3681
md" ###### The respondent intercepts: the largest and the 95% quantile of ``|z|`` over the 2409 respondents."

# ╔═╡ d1e0545d-2bcc-4a43-a01b-d19588c886ed
if compare_stan
	DataFrame(map([("park_1", res_1, post_1), ("park_2", res_2, post_2)]) do (name, res, post)
		z = abs.(compare_posteriors(post, posterior_df(res.fit), [:a_respondent]; labels = ("turing", "stan")).z)
		(model = name, max_abs_z = round(maximum(z); digits = 2), q95_abs_z = round(quantile(z, 0.95); digits = 2))
	end)
end


# ╔═╡ d8f3074a-0efc-45f9-8b1e-14f181bd2843
if compare_stan
	stan_comparison = vcat(res_1.comparison, res_2.comparison; cols = :union)
end

# ╔═╡ afeeee23-673c-46e9-a7e8-0b5694dcc4a6
md"
###### Elapsed times in seconds: `turing_s` the Turing run (4 chains one after another, including the initial metric and, for the first model, Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`), `stan_compile_s` compiling the Stan program.
"

# ╔═╡ d49c8a95-8aa0-4bf8-bd31-675bb97f9b5e
if compare_stan
	stan_timing = DataFrame([res_1.timing, res_2.timing])
end

# ╔═╡ Cell order:
# ╠═73a65d66-ec37-4288-a981-fb4461e3daca
# ╠═b5754d23-2d37-467d-ba50-66b156dc6382
# ╠═60fd0c0b-8981-4dcf-9e34-ff40a9b0bc12
# ╟─15a333e6-17c7-4899-ba50-d744bf8d1c15
# ╟─fdcb359d-8ad7-4b0c-aefa-b2c5680b775e
# ╠═ddf9ef31-9f48-495f-bfc8-d28f7649bf3e
# ╟─8f189ab6-94c2-412e-993f-3fffc57067be
# ╠═9b7511c1-80a9-44ce-a536-ca5284ea6d40
# ╠═bee05bf1-d474-4f52-82fd-bc7feae81c0d
# ╠═b4c25f60-39bf-4266-8b8b-379885a4d3d4
# ╟─5c8f2d83-dd08-4f05-ad6c-b258e825caa4
# ╠═7ad2fa65-cfd2-4b89-af08-6bdb9da491f9
# ╟─5a8d122c-2b7e-4915-bc33-83d25c9fe4ba
# ╟─0ce4a620-f696-492b-985e-1cc6bd30cd8f
# ╠═412fec50-a69d-42f6-b00a-1b34654d2fb9
# ╟─0e19f8a2-34bc-44ab-aeff-45c968ce538b
# ╠═40c0bc69-2c7a-4b03-b481-1d3a4597a4f2
# ╟─92433522-db22-4603-9aff-f038ddd75082
# ╠═f14748eb-6586-4090-a622-36e3b91ca3f8
# ╟─357931b1-289f-4fbf-9541-907018f1939c
# ╠═86954fbe-ca47-4793-b193-058a81c89200
# ╠═96340a4b-0057-4fda-aa1a-c942c5ebd1a3
# ╠═22725aa2-3436-43df-8e75-90fbe6ededa6
# ╠═4bde24eb-3038-4efd-a8f6-b47561ffeaf4
# ╟─8f080973-4d53-4c54-b305-49ef13bcc706
# ╠═ea6abf59-b3d6-4c29-842f-2dc264870f2c
# ╟─c1e53c07-3ee7-4dd0-8bb7-32ac2e0057b8
# ╟─9c29ed64-ce97-40fa-bb8a-300df673ff56
# ╟─d4209b1d-512b-40d3-ac54-84ae727f3e73
# ╠═f3974f95-9811-4dd8-b9b4-f901944cfcdd
# ╠═baf98923-c713-4bed-9b44-f2a229fc5266
# ╠═9fd856d4-ee25-4af8-9e88-b28bab4376af
# ╠═01127355-c5e6-40f5-93fc-e0919eebdee7
# ╟─9ee19b2d-ba2c-4523-9aa7-af0af018b2a5
# ╠═be292e03-5ee9-4e49-b5f1-55d4016e03a5
# ╟─adf999c3-1b94-4692-b2b3-1fefad95bd35
# ╟─2eb2b90f-cc83-4acc-96f4-aec237432d33
# ╠═9ce0b01c-a300-4330-b2e9-e4d39fc418f5
# ╠═b1236a70-acb0-4b59-861a-fdb3c8fc732e
# ╠═62f92fae-f90b-4602-bf66-4071934cfb89
# ╠═56d7a6fe-fb86-4b53-846d-ef85eb9b931e
# ╠═42e93d6f-ea1f-4f66-877e-9f317318aeb8
# ╠═0bc01c19-d4d2-4602-aba9-5bc6b9e93fbc
# ╟─38df4668-dba5-48af-8728-8e60c4ec3681
# ╠═d1e0545d-2bcc-4a43-a01b-d19588c886ed
# ╠═d8f3074a-0efc-45f9-8b1e-14f181bd2843
# ╟─afeeee23-673c-46e9-a7e8-0b5694dcc4a6
# ╠═d49c8a95-8aa0-4bf8-bd31-675bb97f9b5e
