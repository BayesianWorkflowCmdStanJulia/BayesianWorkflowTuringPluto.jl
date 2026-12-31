### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ e6ddb3dc-f706-5099-af46-a5b696eb5c29
using Pkg

# ╔═╡ 5cff6c25-19dc-56f1-a5ae-c02b42e3980e
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ 53623d06-42c3-532c-aaa2-4485dcb6c036
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflow, Turing
	using MCMCChains: Chains
end

# ╔═╡ ec562f61-23d5-5a87-bfcb-f08821aa6eb1
md" ## Chapter 17.4 - Prior specification for regression models, a sleep study: model checking."

# ╔═╡ 64e00d61-55e9-5b63-aa36-2db3ff819181
md" ##### Set page layout for notebook."

# ╔═╡ dc58ecea-2721-5fbc-8fbf-5a1ef6791622
notebook_layout()

# ╔═╡ 108b0003-bd7b-579c-abb1-65445849ab87
md"""
Section 17.4 of the book: PSIS-LOO comparison of the normal and lognormal multilevel models (with refits for observations with high Pareto k), posterior and LOO predictive intervals (Figures 17.10, 17.11), a Student ``t`` data model, LOO-PIT (Figure 17.12), and a log-``t`` model compared with a Jacobian correction.

The models are fitted with Turing.jl; the Stan program of the CmdStan notebook is shown with its translation and run at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ c6cc0178-f8cc-569e-878e-8f16c0363d5d
begin
	sleep = CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame)
	# days 0-1 were adaptation and training, day 2 the baseline: drop days 0-1, day 2 becomes day 0
	sleep = filter(:days => >=(2), sleep)
	sleep.days .-= 2
	subjects = unique(sleep.subj)
	sleep.j = indexin(sleep.subj, subjects)
	(N = nrow(sleep), people = length(subjects), days = extrema(sleep.days))
end

# ╔═╡ 0463b349-71bd-5299-928f-a5ad125135db
md"
All models of the chapter are fitted with one Stan program, which plays the role of the `brms` formulas of the book: a normal, lognormal or Student ``t`` data model (`family`), no varying effects, varying intercepts, or varying intercepts and slopes per person (`K`), and the prior parameters as data. As in `brms`, the predictor is centered, `Intercept` is the intercept at the mean number of days, and `b0` the intercept at day 0. The log prior density `lprior` and the pointwise log likelihood `log_lik` are saved for power-scaling sensitivity analysis and cross validation; `w` can leave observations out of the likelihood.
"

# ╔═╡ 66511d14-5b97-5b99-aec8-d3f0fa03e344
md"""###### The Stan program (`sleep`):
```stan
functions {
  // pointwise log likelihood: 1 normal, 2 lognormal, 3 Student t
  vector pointwise_ll(vector y, vector mu, real sigma, int family, real nu) {
    int N = rows(y);
    vector[N] ll;
    for (n in 1:N) {
      if (family == 1) ll[n] = normal_lpdf(y[n] | mu[n], sigma);
      else if (family == 2) ll[n] = lognormal_lpdf(y[n] | mu[n], sigma);
      else ll[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
    }
    return ll;
  }
}
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] x;                         // days of sleep deprivation
  vector[N] y;                         // reaction time (or its log)
  int<lower=1, upper=3> family;        // 1 normal, 2 lognormal, 3 Student t
  int<lower=0, upper=2> K;             // varying effects: none, intercept, intercept and slope
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=0, upper=1> prior_b_t;     // 0: normal, 1: Student t with 7 degrees of freedom
  real<lower=0> prior_sigma_rate;
  vector<lower=0>[2] prior_sd_rate;
  int<lower=0, upper=1> prior_only;
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  real xbar = mean(x);
  vector[N] xc = x - xbar;
}
parameters {
  real Intercept;                      // intercept at the mean of x
  real b;
  real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=1> nu;
  vector<lower=0>[K] sd_subj;
  cholesky_factor_corr[K] L;
  matrix[K, J] z;
}
transformed parameters {
  matrix[J, K] r = (diag_pre_multiply(sd_subj, L) * z)';
  vector[N] mu = Intercept + b * xc;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd)
                + (prior_b_t == 1 ? student_t_lpdf(b | 7, 0, prior_b_sd) : normal_lpdf(b | 0, prior_b_sd))
                + exponential_lpdf(sigma | prior_sigma_rate);
  if (K >= 1) {
    mu += r[subj, 1];
    lprior += exponential_lpdf(sd_subj | prior_sd_rate[1:K]);
  }
  if (K == 2) {
    mu += r[subj, 2] .* x;
    lprior += lkj_corr_cholesky_lpdf(L | 1);
  }
  if (family == 3) lprior += gamma_lpdf(nu[1] | 2, 0.1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  if (!prior_only) target += dot_product(w, pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1));
}
generated quantities {
  real b0 = Intercept - b * xbar;      // intercept at day 0
  real cor = K == 2 ? multiply_lower_tri_self_transpose(L)[1, 2] : 0;
  vector[N] log_lik = pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1);
  vector[N] y_rep;
  for (n in 1:N) {
    if (family == 1) y_rep[n] = normal_rng(mu[n], sigma);
    else if (family == 2) {
      real ly = normal_rng(mu[n], sigma);
      y_rep[n] = ly < 700 ? exp(ly) : positive_infinity();
    } else y_rep[n] = student_t_rng(nu[1], mu[n], sigma);
  }
}
```
###### The Turing translation: one model, `sleep_model`, with the data NamedTuple `sleep_data(...)` that is passed to Stan as its argument. (The observations are written `d.y[i] ~ ...`: Turing treats the left side as data because `d` is an argument of the model; a local variable `y` would be a new parameter.) The parameters that exist depend on `family` and `K`, as the sizes `family == 3 ? 1 : 0` and `K` of the Stan parameters do; `nu` is a vector of length 1, as in Stan. `cholesky_factor_corr[2] L` with its `lkj_corr_cholesky(1)` prior is `L ~ LKJCholesky(2, 1)`, so the correlation is `L.L[2, 1]`. Stan's `exponential(rate)` is `Exponential(1 / rate)`, `gamma(2, 0.1)` (shape, rate) is `Gamma(2, 10)` (shape, scale), and `student_t(nu, mu, s)` is `LocationScale(mu, s, TDist(nu))`. The weights `w` are 0 or 1, so an observation with weight 0 is skipped. The generated quantities (`b0`, `cor`, `log_lik`, `y_rep`) and `r` and `lprior` are computed from the draws by `sleep_post` in the next cell.
"""

# ╔═╡ b672304e-41ec-5e70-a4f1-686b76da594f
@model function sleep_model(d)
	(; subj, x, w, J, family, K) = d
	Intercept ~ Normal(d.prior_int_mean, d.prior_int_sd)
	if d.prior_b_t == 1
		b ~ LocationScale(0, d.prior_b_sd, TDist(7))
	else
		b ~ Normal(0, d.prior_b_sd)
	end
	sigma ~ Exponential(1 / d.prior_sigma_rate)
	if family == 3
		nu ~ filldist(truncated(Gamma(2, 10); lower = 1), 1)
	end
	if K >= 1
		sd_subj ~ arraydist(Exponential.(1 ./ d.prior_sd_rate[1:K]))
		z ~ filldist(Normal(0, 1), K, J)
	end
	if K == 2
		L ~ LKJCholesky(2, 1)
	end
	d.prior_only == 1 && return nothing
	# varying intercepts r1 and slopes r2: diag(sd_subj) * L * z
	r1 = K >= 1 ? sd_subj[1] .* z[1, :] : zeros(J)
	r2 = K == 2 ? sd_subj[2] .* (L.L[2, 1] .* z[1, :] .+ L.L[2, 2] .* z[2, :]) : zeros(J)
	x_mean = mean(x)
	for i in eachindex(d.y)
		w[i] == 0 && continue
		mu = Intercept + b * (x[i] - x_mean) + r1[subj[i]] + r2[subj[i]] * x[i]
		if family == 1
			d.y[i] ~ Normal(mu, sigma)
		elseif family == 2
			d.y[i] ~ LogNormal(mu, sigma)
		else
			d.y[i] ~ LocationScale(mu, sigma, TDist(nu[1]))
		end
	end
end;


# ╔═╡ 3fcb1c48-f11a-54c6-944b-3a13ae509f88
begin
	# data for the Stan program; the defaults are the priors of the book's first model
	sleep_data(; y = Float64.(sleep.reaction), family = 1, K = 0, prior_int_mean = 250.0, prior_int_sd = 100.0, prior_b_sd = 20.0,
		prior_b_t = 0, prior_sigma_rate = 0.02, prior_sd_rate = [0.04, 0.04], prior_only = 0, w = ones(nrow(sleep))) =
		(N = nrow(sleep), J = length(subjects), subj = sleep.j, x = Float64.(sleep.days), y, family, K,
		 prior_int_mean, prior_int_sd, prior_b_sd, prior_b_t, prior_sigma_rate, prior_sd_rate, prior_only, w)
	# the draws with Stan's generated quantities b0, cor, log_lik and y_rep, and r and lprior
	function sleep_post(chn, d; rng = Xoshiro(1))
		(; K, J, N, family) = d
		post = posterior_df(chn)
		S = nrow(post)
		post.b0 = post.Intercept .- post.b .* mean(d.x)
		post.cor = K == 2 ? post[:, "L.2.1"] : zeros(S)
		r1, r2 = zeros(S, J), zeros(S, J)
		for j in 1:J
			K >= 1 && (r1[:, j] = post[:, "sd_subj.1"] .* post[:, "z.1.$j"])
			K == 2 && (r2[:, j] = post[:, "sd_subj.2"] .* (post[:, "L.2.1"] .* post[:, "z.1.$j"] .+ post[:, "L.2.2"] .* post[:, "z.2.$j"]))
		end
		for (k, r) in zip(1:K, (r1, r2)), j in 1:J
			post[!, "r.$j.$k"] = r[:, j]
		end
		# log prior of the parameters that Stan's lprior includes (not z)
		b_prior = d.prior_b_t == 1 ? LocationScale(0, d.prior_b_sd, TDist(7)) : Normal(0, d.prior_b_sd)
		post.lprior = logpdf.(Normal(d.prior_int_mean, d.prior_int_sd), post.Intercept) .+ logpdf.(b_prior, post.b) .+
			logpdf.(Exponential(1 / d.prior_sigma_rate), post.sigma)
		for k in 1:K
			post.lprior .+= logpdf.(Exponential(1 / d.prior_sd_rate[k]), post[:, "sd_subj.$k"])
		end
		family == 3 && (post.lprior .+= logpdf.(Gamma(2, 10), post[:, "nu.1"]))
		# the data model for observation n in draw s
		xc = d.x .- mean(d.x)
		function y_dist(s, n)
			mu = post.Intercept[s] + post.b[s] * xc[n] + r1[s, d.subj[n]] + r2[s, d.subj[n]] * d.x[n]
			family == 1 ? Normal(mu, post.sigma[s]) : family == 2 ? LogNormal(mu, post.sigma[s]) :
				LocationScale(mu, post.sigma[s], TDist(post[s, "nu.1"]))
		end
		dists = [y_dist(s, n) for s in 1:S, n in 1:N]
		for n in 1:N
			post[!, "log_lik.$n"] = logpdf.(dists[:, n], d.y[n])
		end
		for n in 1:N
			post[!, "y_rep.$n"] = rand.(rng, dists[:, n])
		end
		post
	end
	# fit a model with Turing: the chains, the data and the draws with the generated quantities
	function fit_sleep(; seed = 1234, kwargs...)
		d = sleep_data(; kwargs...)
		chn = turing_sample(sleep_model(d); rng = Xoshiro(seed))
		(; chn, data = d, post = sleep_post(chn, d; rng = Xoshiro(seed + 1)))
	end
	draws_of(post, name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
	# posterior summary in the style of brms
	function brms_summary(fit, vars)
		post = fit.post
		DataFrame([(parameter = v, Estimate = mean(post[:, v]), Est_Error = std(post[:, v]),
			l_95 = quantile(post[:, v], 0.025), u_95 = quantile(post[:, v], 0.975)) for v in vars])
	end
end;


# ╔═╡ 1d9d7990-3140-560f-adb1-146d6840fb0b
begin
	ln_priors = (prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 6.0, prior_sd_rate = [6.0, 10.0])
	lin_priors = (prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.1])
	settings = Dict(
		"fit3" => (; K = 1, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.04]),
		"fit4" => (; K = 2, lin_priors...),
		"fit5" => (; family = 2, K = 2, ln_priors...),
		"fit3t" => (; family = 3, K = 1, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.04]),
		"fit4t" => (; family = 3, K = 2, lin_priors...),
		# log-t: the t model for log reaction times, with the priors of fit4t as in the book's update()
		"fit4lt" => (; family = 3, K = 2, y = log.(Float64.(sleep.reaction)), lin_priors...))
	fits = Dict(name => fit_sleep(; s...) for (name, s) in settings)
end;

# ╔═╡ 1b30c1b3-6dc7-5a34-8d8c-542537dc3cb5
DataFrame([(model = n, divergences = divergences(fits[n].chn),
	elapsed_s = round(turing_elapsed(fits[n].chn); digits = 1)) for n in ["fit3", "fit4", "fit5", "fit3t", "fit4t", "fit4lt"]])


# ╔═╡ d6b38469-aef6-5418-9393-314340c691c1
md"
PSIS-LOO with refits: for observations with Pareto ``k > 0.7`` the model is refitted without the observation (``w_i = 0``), and its log predictive density is computed from the refit, like `reloo = TRUE` in `brms`.
"

# ╔═╡ 525e84aa-3374-500a-bc46-2b11268f8f78
function loo_reloo(name; kmax = 0.7)
	post = fits[name].post
	ll = draws_of(post, "log_lik", nrow(sleep))
	_, loos, ks = psisloo(ll)
	loos = copy(loos)
	for i in findall(>(kmax), ks)
		w = ones(nrow(sleep)); w[i] = 0
		refit = fit_sleep(; settings[name]..., w).post
		lli = refit[:, "log_lik.$i"]
		loos[i] = maximum(lli) + log(mean(exp.(lli .- maximum(lli))))
	end
	(loos = loos, ks = ks, refits = count(>(kmax), ks))
end;

# ╔═╡ 974ca63b-55c9-5d15-a6b6-67f9aad8a3d4
begin
	loo = Dict(name => loo_reloo(name) for name in ["fit3", "fit4", "fit5", "fit3t", "fit4t"])
	DataFrame([(model = n, elpd_loo = sum(loo[n].loos), refits = loo[n].refits) for n in ["fit3", "fit4", "fit5", "fit3t", "fit4t"]])
end

# ╔═╡ 33c3b6a7-3ac0-50f8-a91e-a7ce67ff798e
loo_compare(["fit5" => loo["fit5"].loos, "fit4" => loo["fit4"].loos])

# ╔═╡ 9a2d583b-d034-533d-a760-83cc3f49e08b
md"
The book: fit4 ``-10.6`` (se 4.1) relative to the lognormal fit5. The lognormal model predicts better. The refits matter here: fit4 and fit5 each have a few observations with ``k > 0.7`` (the number depends on the draws; see the table above).

#### Figure 17.10: posterior predictive intervals (50% and 90%) and the observations, normal and lognormal multilevel models.
"

# ╔═╡ 5eb4ab7b-9080-5bb8-b85a-a351eafaa82f
function interval_plot!(ax, lo50, hi50, lo90, hi90, med)
	n = eachindex(sleep.reaction)
	rangebars!(ax, n, lo90, hi90; color = (:steelblue, 0.4), linewidth = 1)
	rangebars!(ax, n, lo50, hi50; color = :steelblue, linewidth = 2)
	scatter!(ax, n, med; color = :steelblue, markersize = 4)
	scatter!(ax, n, sleep.reaction; color = :black, markersize = 5)
	ax
end;

# ╔═╡ 6e5d4acf-c2e0-56b5-8b09-3faab23ac615
let
	f = Figure(; size = (1100, 400))
	for (i, name) in enumerate(["fit4", "fit5"])
		yrep = draws_of(fits[name].post, "y_rep", nrow(sleep))
		q(p) = [quantile(c, p) for c in eachcol(yrep)]
		interval_plot!(Axis(f[1, i]; xlabel = "Data point (index)", ylabel = "Reaction time (ms)", title = name), q(0.25), q(0.75), q(0.05), q(0.95), q(0.5))
	end
	f
end

# ╔═╡ a8a67539-74c7-5b79-940a-920d170d67f4
md" #### Figure 17.11: LOO predictive intervals for the normal multilevel model (PSIS-weighted quantiles)."

# ╔═╡ b722b603-7c91-5638-94ed-462d8db6c644
let post = fits["fit4"].post
	yrep = draws_of(post, "y_rep", nrow(sleep))
	w, _ = psis_weights(draws_of(post, "log_lik", nrow(sleep)))
	q(p) = [quantile(yrep[:, i], Weights(w[:, i]), p) for i in 1:nrow(sleep)]
	f = Figure(; size = (650, 400))
	interval_plot!(Axis(f[1, 1]; xlabel = "Data point (index)", ylabel = "Reaction time (ms)", title = "fit4, LOO predictive intervals"), q(0.25), q(0.75), q(0.05), q(0.95), q(0.5))
	f
end

# ╔═╡ 7d71f707-1ad6-5399-a136-8073597c5aa9
md"
Some observations are far outside the intervals. A Student ``t`` data model (``\nu \sim \text{gamma}(2, 0.1)``, ``\nu > 1``, the `brms` default) allows for these outliers:
"

# ╔═╡ 411d9ce4-44e8-5ea9-a184-9006f6ec6714
brms_summary(fits["fit4t"], ["sd_subj.1", "sd_subj.2", "cor", "b0", "b", "sigma", "nu.1"])

# ╔═╡ 186ffca3-4e87-5369-bcb3-84a90712ab64
md"
The book: ``\sigma`` 12.23 (1.72) and ``\nu`` 2.63 (1.55, 4.40): much thicker tails than the normal.

#### Figure 17.12: LOO-PIT ECDF with 95% simultaneous band, normal and ``t`` multilevel models.
"

# ╔═╡ d7d857d0-892e-5f92-a32d-7cd3783b14ef
let
	f = Figure(; size = (1000, 420))
	z, lo, hi = pit_ecdf_band(nrow(sleep))
	for (i, name) in enumerate(["fit4", "fit4t"])
		post = fits[name].post
		pit = loo_pit(draws_of(post, "y_rep", nrow(sleep)), Float64.(sleep.reaction), draws_of(post, "log_lik", nrow(sleep)))
		ax = Axis(f[1, i]; xlabel = "LOO-PIT", ylabel = "ECDF", title = name, aspect = 1)
		band!(ax, z, lo, hi; color = (:grey, 0.3))
		lines!(ax, [0, 1], [0, 1]; color = :grey)
		e = ecdf(pit)
		lines!(ax, z, e.(z); color = :black)
	end
	f
end

# ╔═╡ 9c35990a-2c13-5fd2-b08b-f041535ed597
md"
The normal model's ECDF is S-shaped: the LOO predictive distributions are too wide for most observations, because a few outliers inflate ``\sigma``. The ``t`` model is well calibrated. (The book also shows the POT uniformity test of Tesso and Vehtari; here only the simultaneous ECDF band is drawn.)
"

# ╔═╡ 74d75784-ad18-5a54-bf59-8a2646f7b1e2
loo_compare(["fit4t" => loo["fit4t"].loos, "fit4" => loo["fit4"].loos])

# ╔═╡ f5d7ed2c-afce-561b-97c4-4163a0dadfa6
md"
The book: fit4 ``-38.7`` (se 12.5). Adding the varying slopes helps more with the ``t`` model, which separates outliers from differences between people (book: ``-15.3`` (9.0) for fit3 against fit4, ``-44.8`` (8.6) for fit3t against fit4t):
"

# ╔═╡ 3e69b063-89cc-529e-87fc-88533538e27f
vcat(loo_compare(["fit4" => loo["fit4"].loos, "fit3" => loo["fit3"].loos]), loo_compare(["fit4t" => loo["fit4t"].loos, "fit3t" => loo["fit3t"].loos]))

# ╔═╡ adf777fa-ad66-577a-b685-8072c774f883
md"
### The log-``t`` model
The log-``t`` model fits ``\log y``, so its log predictive densities are for ``\log y``. To compare them with the ``t`` model on ``y``, add the log Jacobian ``\log |d \log y / dy| = -\log y``.
"

# ╔═╡ c6a215f5-6b56-5957-9bb4-4b290bb798f7
begin
	_, loos_4lt, ks_4lt = psisloo(draws_of(fits["fit4lt"].post, "log_lik", nrow(sleep)))
	(max_k_fit4lt = maximum(ks_4lt), comparison = loo_compare(["fit4lt" => loos_4lt .- log.(sleep.reaction), "fit4t" => loo["fit4t"].loos]))
end

# ╔═╡ da986b83-344a-5c6b-9127-411c9988fce1
md"
The book: fit4t ``-3.7`` (se 2.2) relative to fit4lt. With ``|\text{elpd\_diff}| < 4`` the standard error is likely underestimated and the normal approximation unreliable, but the difference is small anyway: no practical difference in predictive performance.
"

# ╔═╡ 916d2be9-66ab-5753-acb9-905552af9060
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for each of the six models (not for the refits of PSIS-LOO), and both posteriors side by side: the parameters, `b0`, `cor` and the person effects `r` (the standardized effects `z` and the Cholesky factor are compared through `r` and `cor`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 0745d3fd-d6b4-563c-baf5-98aff94db7a5
stan_sleep = "
functions {
  // pointwise log likelihood: 1 normal, 2 lognormal, 3 Student t
  vector pointwise_ll(vector y, vector mu, real sigma, int family, real nu) {
    int N = rows(y);
    vector[N] ll;
    for (n in 1:N) {
      if (family == 1) ll[n] = normal_lpdf(y[n] | mu[n], sigma);
      else if (family == 2) ll[n] = lognormal_lpdf(y[n] | mu[n], sigma);
      else ll[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
    }
    return ll;
  }
}
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] x;                         // days of sleep deprivation
  vector[N] y;                         // reaction time (or its log)
  int<lower=1, upper=3> family;        // 1 normal, 2 lognormal, 3 Student t
  int<lower=0, upper=2> K;             // varying effects: none, intercept, intercept and slope
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=0, upper=1> prior_b_t;     // 0: normal, 1: Student t with 7 degrees of freedom
  real<lower=0> prior_sigma_rate;
  vector<lower=0>[2] prior_sd_rate;
  int<lower=0, upper=1> prior_only;
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  real xbar = mean(x);
  vector[N] xc = x - xbar;
}
parameters {
  real Intercept;                      // intercept at the mean of x
  real b;
  real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=1> nu;
  vector<lower=0>[K] sd_subj;
  cholesky_factor_corr[K] L;
  matrix[K, J] z;
}
transformed parameters {
  matrix[J, K] r = (diag_pre_multiply(sd_subj, L) * z)';
  vector[N] mu = Intercept + b * xc;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd)
                + (prior_b_t == 1 ? student_t_lpdf(b | 7, 0, prior_b_sd) : normal_lpdf(b | 0, prior_b_sd))
                + exponential_lpdf(sigma | prior_sigma_rate);
  if (K >= 1) {
    mu += r[subj, 1];
    lprior += exponential_lpdf(sd_subj | prior_sd_rate[1:K]);
  }
  if (K == 2) {
    mu += r[subj, 2] .* x;
    lprior += lkj_corr_cholesky_lpdf(L | 1);
  }
  if (family == 3) lprior += gamma_lpdf(nu[1] | 2, 0.1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  if (!prior_only) target += dot_product(w, pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1));
}
generated quantities {
  real b0 = Intercept - b * xbar;      // intercept at day 0
  real cor = K == 2 ? multiply_lower_tri_self_transpose(L)[1, 2] : 0;
  vector[N] log_lik = pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1);
  vector[N] y_rep;
  for (n in 1:N) {
    if (family == 1) y_rep[n] = normal_rng(mu[n], sigma);
    else if (family == 2) {
      real ly = normal_rng(mu[n], sigma);
      y_rep[n] = ly < 700 ? exp(ly) : positive_infinity();
    } else y_rep[n] = student_t_rng(nu[1], mu[n], sigma);
  }
}
";

# ╔═╡ b37c9e53-fb9b-5a37-93ff-21fa37ca972c
# Set to true to fit the Stan model and compare it with the Turing result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ be070545-70bc-508f-bab7-6f917ce2053c
if compare_stan
	using CmdStan
end

# ╔═╡ f71246a1-855c-5fc4-b9d8-70fcf503a63b
# the parameters to compare; cor is the constant 0 unless K = 2
stan_params(m) = m.K == 2 ? [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :cor, :r] : [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :r];

# ╔═╡ d4f038d4-1724-5bd7-8954-37d7682a0674
if compare_stan
	res_fit3 = compare_with_stan("fit3", stan_sleep, sleep_data(; settings["fit3"]...), fits["fit3"].post; seed = 1234, params = stan_params(fits["fit3"].data))
	res_fit3.comparison
end

# ╔═╡ 728606ba-5403-5bd6-bc3a-c9ef85f9e5d0
if compare_stan
	res_fit4 = compare_with_stan("fit4", stan_sleep, sleep_data(; settings["fit4"]...), fits["fit4"].post; seed = 1234, params = stan_params(fits["fit4"].data))
	res_fit4.comparison
end

# ╔═╡ 5bd4e120-c1cf-567f-ba50-354e14f910da
if compare_stan
	res_fit5 = compare_with_stan("fit5", stan_sleep, sleep_data(; settings["fit5"]...), fits["fit5"].post; seed = 1234, params = stan_params(fits["fit5"].data))
	res_fit5.comparison
end

# ╔═╡ e808a866-7de2-5e5f-affe-701633b28c21
if compare_stan
	res_fit3t = compare_with_stan("fit3t", stan_sleep, sleep_data(; settings["fit3t"]...), fits["fit3t"].post; seed = 1234, params = stan_params(fits["fit3t"].data))
	res_fit3t.comparison
end

# ╔═╡ 21b34483-c03f-5669-b4df-68a67f5bece0
if compare_stan
	res_fit4t = compare_with_stan("fit4t", stan_sleep, sleep_data(; settings["fit4t"]...), fits["fit4t"].post; seed = 1234, params = stan_params(fits["fit4t"].data))
	res_fit4t.comparison
end

# ╔═╡ 0096e402-d6e9-593a-b0ea-ba584872c8f3
if compare_stan
	res_fit4lt = compare_with_stan("fit4lt", stan_sleep, sleep_data(; settings["fit4lt"]...), fits["fit4lt"].post; seed = 1234, params = stan_params(fits["fit4lt"].data))
	res_fit4lt.comparison
end

# ╔═╡ 5f5cc957-08f3-58f6-8148-c384d7fb2c84
if compare_stan
	stan_comparison = vcat(res_fit3.comparison, res_fit4.comparison, res_fit5.comparison, res_fit3t.comparison, res_fit4t.comparison, res_fit4lt.comparison; cols = :union)
	(largest_abs_z = maximum(abs, stan_comparison.z),)
end

# ╔═╡ 16364c13-63ab-5914-84a0-af228acb2d6a
md"
###### Elapsed times in seconds: `turing_s` is the Turing run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ 31b076fc-16ef-5f9a-ac99-ea64f3637e80
if compare_stan
	stan_timing = DataFrame([res_fit3.timing, res_fit4.timing, res_fit5.timing, res_fit3t.timing, res_fit4t.timing, res_fit4lt.timing])
end

# ╔═╡ Cell order:
# ╠═e6ddb3dc-f706-5099-af46-a5b696eb5c29
# ╠═5cff6c25-19dc-56f1-a5ae-c02b42e3980e
# ╠═53623d06-42c3-532c-aaa2-4485dcb6c036
# ╟─ec562f61-23d5-5a87-bfcb-f08821aa6eb1
# ╟─64e00d61-55e9-5b63-aa36-2db3ff819181
# ╠═dc58ecea-2721-5fbc-8fbf-5a1ef6791622
# ╟─108b0003-bd7b-579c-abb1-65445849ab87
# ╠═c6cc0178-f8cc-569e-878e-8f16c0363d5d
# ╟─0463b349-71bd-5299-928f-a5ad125135db
# ╟─66511d14-5b97-5b99-aec8-d3f0fa03e344
# ╠═b672304e-41ec-5e70-a4f1-686b76da594f
# ╠═3fcb1c48-f11a-54c6-944b-3a13ae509f88
# ╠═1d9d7990-3140-560f-adb1-146d6840fb0b
# ╠═1b30c1b3-6dc7-5a34-8d8c-542537dc3cb5
# ╟─d6b38469-aef6-5418-9393-314340c691c1
# ╠═525e84aa-3374-500a-bc46-2b11268f8f78
# ╠═974ca63b-55c9-5d15-a6b6-67f9aad8a3d4
# ╠═33c3b6a7-3ac0-50f8-a91e-a7ce67ff798e
# ╟─9a2d583b-d034-533d-a760-83cc3f49e08b
# ╠═5eb4ab7b-9080-5bb8-b85a-a351eafaa82f
# ╠═6e5d4acf-c2e0-56b5-8b09-3faab23ac615
# ╟─a8a67539-74c7-5b79-940a-920d170d67f4
# ╠═b722b603-7c91-5638-94ed-462d8db6c644
# ╟─7d71f707-1ad6-5399-a136-8073597c5aa9
# ╠═411d9ce4-44e8-5ea9-a184-9006f6ec6714
# ╟─186ffca3-4e87-5369-bcb3-84a90712ab64
# ╠═d7d857d0-892e-5f92-a32d-7cd3783b14ef
# ╟─9c35990a-2c13-5fd2-b08b-f041535ed597
# ╠═74d75784-ad18-5a54-bf59-8a2646f7b1e2
# ╟─f5d7ed2c-afce-561b-97c4-4163a0dadfa6
# ╠═3e69b063-89cc-529e-87fc-88533538e27f
# ╟─adf777fa-ad66-577a-b685-8072c774f883
# ╠═c6a215f5-6b56-5957-9bb4-4b290bb798f7
# ╟─da986b83-344a-5c6b-9127-411c9988fce1
# ╟─916d2be9-66ab-5753-acb9-905552af9060
# ╠═0745d3fd-d6b4-563c-baf5-98aff94db7a5
# ╠═b37c9e53-fb9b-5a37-93ff-21fa37ca972c
# ╠═be070545-70bc-508f-bab7-6f917ce2053c
# ╠═f71246a1-855c-5fc4-b9d8-70fcf503a63b
# ╠═d4f038d4-1724-5bd7-8954-37d7682a0674
# ╠═728606ba-5403-5bd6-bc3a-c9ef85f9e5d0
# ╠═5bd4e120-c1cf-567f-ba50-354e14f910da
# ╠═e808a866-7de2-5e5f-affe-701633b28c21
# ╠═21b34483-c03f-5669-b4df-68a67f5bece0
# ╠═0096e402-d6e9-593a-b0ea-ba584872c8f3
# ╠═5f5cc957-08f3-58f6-8148-c384d7fb2c84
# ╟─16364c13-63ab-5914-84a0-af228acb2d6a
# ╠═31b076fc-16ef-5f9a-ac99-ea64f3637e80
