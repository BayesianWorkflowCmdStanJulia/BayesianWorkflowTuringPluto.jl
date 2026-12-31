### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 24896a35-ea0a-5834-9f4b-9a1298f20a54
using Pkg

# ╔═╡ ee2dd745-2a72-5104-9878-4bceb331d619
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ 19fc9839-f0db-5761-ac96-457dae941596
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflow, Turing
	using MCMCChains: Chains
end

# ╔═╡ 6b827185-2540-5c40-beda-0080532a0f47
md" ## Chapter 17.2 - Prior specification for regression models, a sleep study: priors for linear multilevel models."

# ╔═╡ d0aa7a15-aadf-5573-b78a-cd3ce9a05c5a
md" ##### Set page layout for notebook."

# ╔═╡ a064c9bf-6b1b-57f3-a13c-99ab10a766d9
notebook_layout()

# ╔═╡ ae73e7c5-0993-5bae-a597-b5c485ebb0c9
md"""
Section 17.2 of the book: varying intercepts per person, then varying intercepts and slopes with an LKJ prior on their correlation (Figures 17.5-17.7).

The models are fitted with Turing.jl; the Stan program of the CmdStan notebook is shown with its translation and run at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 47c64a7a-c65a-5f1c-a1f5-17e2daba99a1
begin
	sleep = CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame)
	# days 0-1 were adaptation and training, day 2 the baseline: drop days 0-1, day 2 becomes day 0
	sleep = filter(:days => >=(2), sleep)
	sleep.days .-= 2
	subjects = unique(sleep.subj)
	sleep.j = indexin(sleep.subj, subjects)
	(N = nrow(sleep), people = length(subjects), days = extrema(sleep.days))
end

# ╔═╡ db6a66a0-3dbb-52f2-9087-9e3d33758b49
md"
All models of the chapter are fitted with one Stan program, which plays the role of the `brms` formulas of the book: a normal, lognormal or Student ``t`` data model (`family`), no varying effects, varying intercepts, or varying intercepts and slopes per person (`K`), and the prior parameters as data. As in `brms`, the predictor is centered, `Intercept` is the intercept at the mean number of days, and `b0` the intercept at day 0. The log prior density `lprior` and the pointwise log likelihood `log_lik` are saved for power-scaling sensitivity analysis and cross validation; `w` can leave observations out of the likelihood.
"

# ╔═╡ 5927e86e-e2e6-58c5-a24b-49069a7eca82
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

# ╔═╡ a32c4614-78de-52d3-a7db-bee77641393a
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


# ╔═╡ dee22676-e28c-51fe-8ea4-37d960bd4b25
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


# ╔═╡ 8796d189-9f68-5093-a27c-6fb080c6a92a
# person-specific regression lines: posterior median and 95% interval of the expected reaction time
function person_lines(fit; lognormal = false, title = "")
	post = fit.post
	J = length(subjects)
	f = Figure(; size = (1100, 560))
	Label(f[0, 1:6], title; fontsize = 15)
	xs = 0:7
	for j in 1:J
		ax = Axis(f[(j - 1) ÷ 6 + 1, (j - 1) % 6 + 1]; title = string(subjects[j]), xticks = 0:2:7,
			ylabel = (j - 1) % 6 == 0 ? "Reaction time (ms)" : "")
		eta = [post.b0[s] + post[s, "r.$j.1"] + (post.b[s] + post[s, "r.$j.2"]) * x for s in 1:nrow(post), x in xs]
		Ey = lognormal ? exp.(eta .+ post.sigma .^ 2 ./ 2) : eta
		band!(ax, xs, [quantile(c, 0.025) for c in eachcol(Ey)], [quantile(c, 0.975) for c in eachcol(Ey)]; color = (:steelblue, 0.3))
		lines!(ax, xs, [median(c) for c in eachcol(Ey)]; color = :steelblue)
		dj = sleep[sleep.j .== j, :]
		scatter!(ax, dj.days, dj.reaction; color = :black, markersize = 5)
		ylims!(ax, 150, 500)
	end
	f
end;

# ╔═╡ 5df6ce85-503b-5ca6-825f-648a9a41cc3b
md"
### Varying intercepts
``\sigma`` gets an exponential(1/25) prior now that part of the variation is explained by the persons, and the standard deviation of the person intercepts the same prior.
"

# ╔═╡ 0848d307-934c-5509-93a8-fdbb2ecba382
begin
	fit3 = fit_sleep(; K = 1, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.04])
	brms_summary(fit3, ["sd_subj.1", "b0", "b", "sigma"])
end

# ╔═╡ b12a8c3b-27b8-54af-9042-18aff06f74b1
sampler_summary(fit3.chn)


# ╔═╡ 0d1e63a0-44c0-5041-8517-f5487b384edd
md"
The book: sd(Intercept) 43.56 (8.23), Intercept 267.56 (11.16), Days 11.41 (1.13), ``\sigma`` 30.46 (2.00).
"

# ╔═╡ eaba0cc7-5a8a-5961-9e20-d1459f2b07d0
md"
### Varying intercepts and slopes
The person-specific intercepts and slopes get a bivariate normal prior with standard deviations ``\tau_0 \sim \text{exponential}(1/25)``, ``\tau_1 \sim \text{exponential}(1/10)`` and an LKJ(1) prior on their correlation matrix. The marginal prior of one correlation under an LKJ(``\eta``) prior on a ``d \times d`` matrix is ``(\rho + 1)/2 \sim \text{beta}(\eta - 1 + d/2, \eta - 1 + d/2)``: uniform for ``d = 2``, but increasingly concentrated around 0 for larger matrices.

#### Figure 17.5: marginal prior of a correlation under LKJ(1).
"

# ╔═╡ f3bed28e-ca78-569c-bd99-8edca0242038
let
	x = -0.999:0.001:0.999
	f = Figure(; size = (600, 350))
	ax = Axis(f[1, 1]; xlabel = "ρ", ylabel = "Density")
	for d in (2, 5, 10)
		a = 1 + (d - 2) / 2
		lines!(ax, x, pdf.(Beta(a, a), (x .+ 1) ./ 2) ./ 2; label = "d = $d")
	end
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 0480e7a9-1453-561f-85c0-ebeca75c3342
begin
	fit4 = fit_sleep(; K = 2, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.1])
	brms_summary(fit4, ["sd_subj.1", "sd_subj.2", "cor", "b0", "b", "sigma"])
end

# ╔═╡ 0c141406-14bb-59c7-8513-e1f97833334f
sampler_summary(fit4.chn)


# ╔═╡ 9932e063-bcaa-5171-bf69-5c62f40583a4
md"
The book: sd(Intercept) 31.72 (7.34), sd(Days) 7.25 (1.82), cor 0.21 (95% interval -0.38 to 0.78), Intercept 267.54 (8.61), Days 11.26 (2.03), ``\sigma`` 25.93 (1.81).
"

# ╔═╡ b58a0269-6b3f-5308-8cd8-2313f10673e4
md" #### Figure 17.6: person-specific regression lines."

# ╔═╡ de5b09f7-af99-5ed0-bbab-d71a94b4a68b
person_lines(fit4; title = "Linear model with varying intercepts and slopes")

# ╔═╡ 73aa1b96-e803-5bd9-892d-6127b7359352
md" #### Figure 17.7: partial pooling of the person-specific coefficients."

# ╔═╡ 6c253572-7f05-5b9d-b8a2-dec55dddf440
let post = fit4.post
	J = length(subjects)
	# separate least squares fits per person (no pooling)
	sep = map(1:J) do j
		dj = sleep[sleep.j .== j, :]
		X = [ones(nrow(dj)) dj.days]
		X \ dj.reaction
	end
	pooled = [(mean(post.b0 .+ post[:, "r.$j.1"]), mean(post.b .+ post[:, "r.$j.2"])) for j in 1:J]
	f = Figure(; size = (650, 500))
	ax = Axis(f[1, 1]; xlabel = "Intercept estimate", ylabel = "Slope estimate", title = "Separate fits (open) and multilevel model (filled)")
	for j in 1:J
		lines!(ax, [sep[j][1], pooled[j][1]], [sep[j][2], pooled[j][2]]; color = :grey)
	end
	scatter!(ax, first.(sep), last.(sep); color = :white, strokecolor = :black, strokewidth = 1)
	scatter!(ax, first.(pooled), last.(pooled); color = :black)
	scatter!(ax, [mean(post.b0)], [mean(post.b)]; color = :red, marker = :cross, markersize = 15)
	f
end

# ╔═╡ a3816ebf-4368-59e2-9e37-f060f9440f29
md"
The multilevel model pulls the person-specific estimates toward the common intercept and slope (the red cross), the most for persons whose separate estimates are extreme.
"

# ╔═╡ 71c405a1-8cbe-59e0-8f90-d5b64bd6511f
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for each model, and both posteriors side by side: the parameters, `b0`, `cor` and the person effects `r` (the standardized effects `z` and the Cholesky factor are compared through `r` and `cor`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ d3c22f8b-f8b6-549c-9c3d-e951aef32779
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

# ╔═╡ 64ad0b1e-a17d-5c6f-90a5-a2df8387d582
# Set to true to fit the Stan model and compare it with the Turing result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ b2c8515f-0025-5e27-94f4-c71ad4bf2550
if compare_stan
	using CmdStan
end

# ╔═╡ f4c34484-b0f8-593d-a8d4-8bb6e4b59108
# the parameters to compare; cor is the constant 0 unless K = 2
stan_params(m) = m.K == 2 ? [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :cor, :r] : [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :r];

# ╔═╡ 22e7759d-5ced-5e2c-a039-7b123eb7d50e
if compare_stan
	res_fit3 = compare_with_stan("fit3", stan_sleep, sleep_data(; K = 1, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.04]), fit3.post; seed = 1234, params = stan_params(fit3.data))
	res_fit3.comparison
end

# ╔═╡ ff654cbe-2c4e-55c3-8fb3-94a502218a03
if compare_stan
	res_fit4 = compare_with_stan("fit4", stan_sleep, sleep_data(; K = 2, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.1]), fit4.post; seed = 1234, params = stan_params(fit4.data))
	res_fit4.comparison
end

# ╔═╡ 0e9407d8-fde1-5529-94c4-45876641d493
if compare_stan
	stan_comparison = vcat(res_fit3.comparison, res_fit4.comparison; cols = :union)
	(largest_abs_z = maximum(abs, stan_comparison.z),)
end

# ╔═╡ d3d06e4a-77ce-50fa-84fb-35d58d35a3f5
md"
###### Elapsed times in seconds: `turing_s` is the Turing run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ f8bec5c0-e0d9-519f-a9e6-6447681bfdaa
if compare_stan
	stan_timing = DataFrame([res_fit3.timing, res_fit4.timing])
end

# ╔═╡ Cell order:
# ╠═24896a35-ea0a-5834-9f4b-9a1298f20a54
# ╠═ee2dd745-2a72-5104-9878-4bceb331d619
# ╠═19fc9839-f0db-5761-ac96-457dae941596
# ╟─6b827185-2540-5c40-beda-0080532a0f47
# ╟─d0aa7a15-aadf-5573-b78a-cd3ce9a05c5a
# ╠═a064c9bf-6b1b-57f3-a13c-99ab10a766d9
# ╟─ae73e7c5-0993-5bae-a597-b5c485ebb0c9
# ╠═47c64a7a-c65a-5f1c-a1f5-17e2daba99a1
# ╟─db6a66a0-3dbb-52f2-9087-9e3d33758b49
# ╟─5927e86e-e2e6-58c5-a24b-49069a7eca82
# ╠═a32c4614-78de-52d3-a7db-bee77641393a
# ╠═dee22676-e28c-51fe-8ea4-37d960bd4b25
# ╠═8796d189-9f68-5093-a27c-6fb080c6a92a
# ╟─5df6ce85-503b-5ca6-825f-648a9a41cc3b
# ╠═0848d307-934c-5509-93a8-fdbb2ecba382
# ╠═b12a8c3b-27b8-54af-9042-18aff06f74b1
# ╟─0d1e63a0-44c0-5041-8517-f5487b384edd
# ╟─eaba0cc7-5a8a-5961-9e20-d1459f2b07d0
# ╠═f3bed28e-ca78-569c-bd99-8edca0242038
# ╠═0480e7a9-1453-561f-85c0-ebeca75c3342
# ╠═0c141406-14bb-59c7-8513-e1f97833334f
# ╟─9932e063-bcaa-5171-bf69-5c62f40583a4
# ╟─b58a0269-6b3f-5308-8cd8-2313f10673e4
# ╠═de5b09f7-af99-5ed0-bbab-d71a94b4a68b
# ╟─73aa1b96-e803-5bd9-892d-6127b7359352
# ╠═6c253572-7f05-5b9d-b8a2-dec55dddf440
# ╟─a3816ebf-4368-59e2-9e37-f060f9440f29
# ╟─71c405a1-8cbe-59e0-8f90-d5b64bd6511f
# ╠═d3c22f8b-f8b6-549c-9c3d-e951aef32779
# ╠═64ad0b1e-a17d-5c6f-90a5-a2df8387d582
# ╠═b2c8515f-0025-5e27-94f4-c71ad4bf2550
# ╠═f4c34484-b0f8-593d-a8d4-8bb6e4b59108
# ╠═22e7759d-5ced-5e2c-a039-7b123eb7d50e
# ╠═ff654cbe-2c4e-55c3-8fb3-94a502218a03
# ╠═0e9407d8-fde1-5529-94c4-45876641d493
# ╟─d3d06e4a-77ce-50fa-84fb-35d58d35a3f5
# ╠═f8bec5c0-e0d9-519f-a9e6-6447681bfdaa
