### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ c5c0caf5-6f39-4ffe-a221-01a4e836d1ca
using Pkg

# ╔═╡ 43c40dc7-6c92-4389-bb48-171b7502f8e7
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ 319aa648-a7b0-4b38-97d6-629e0dbe78d7
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflow, Turing
	using MCMCChains: Chains
end

# ╔═╡ 197c549e-5c4d-4f94-bc39-8b127ec83da4
md" ## Chapter 21.3 - Posterior predictive checking, stochastic learning in dogs: further model checking."

# ╔═╡ 5931d4c4-b254-4c6f-a0c1-5c9862c3563a
md" ##### Set page layout for notebook."

# ╔═╡ 4264a4b4-eb4e-4464-91cb-80fc9d309976
notebook_layout()

# ╔═╡ 1a4196aa-8189-4a24-bbf4-eec3ed0be9e1
md"""
Section 21.3 of the book: further checks of the two best models, the hierarchical logistic regression (model 0h) and the hierarchical two-parameter logarithmic model (model 4): a test statistic (Figure 21.5), predictions for individual dogs (Figure 21.6), calibration and PAV-adjusted residuals (Figures 21.7, 21.8), prior sensitivity (Figure 21.9) and leave-future-out cross validation.

In this Turing.jl version of the notebook each Stan program is shown as Stan code, followed by its Turing translation (as in notebook 21.01); the Stan programs themselves are run only in the comparison section at the end.
"""


# ╔═╡ 5db136e5-bcd5-4d2e-85ff-55bb6fe96f6d
begin
	dog_lines = filter(!isempty ∘ strip, readlines(bw_datadir("dogs", "dogs.dat"))[3:end])
	# 30 dogs × 25 trials, 1 = shock, 0 = avoidance
	shock = reduce(vcat, [permutedims(Int.(split(l)[2:26] .== "S")) for l in dog_lines])
	J, T = size(shock)
	dogs_data = (J = J, T = T, y = shock, T_obs = T)
	(dogs = J, trials = T, shocks = sum(shock))
end

# ╔═╡ 82e0d764-26b6-46d6-896c-b09da1e554ef
begin
	# y_rep draws as an array draws × dogs × trials
	function yrep_array(post, J, T)
		Y = Array{Int}(undef, nrow(post), J, T)
		for j in 1:J, t in 1:T
			Y[:, j, t] = post[:, "y_rep.$j.$t"]
		end
		Y
	end
	# draws × observations matrices, observations (dog, trial) for trials 2..T, dog fastest
	obs_names(name, J, T; shift = 0) = ["$name.$j.$(t - shift)" for t in 2:T for j in 1:J]
	loglik_matrix(post, J, T) = Matrix(post[:, obs_names("log_lik", J, T; shift = 1)])
	p_matrix(post, J, T) = Matrix(post[:, obs_names("p", J, T)])
	# a heat map of shocks (dark) and avoidances, dogs ordered by the trial of their last shock
	function plot_dogs!(ax, y)
		last_shock = [findlast(==(1), y[j, :]) for j in axes(y, 1)]
		yo = y[sortperm(last_shock), :]
		heatmap!(ax, 1:size(yo, 2), 1:size(yo, 1), permutedims(yo); colormap = [:lightyellow, :darkred])
		hidedecorations!(ax)
		ax
	end
end;

# ╔═╡ e0c0ddda-6652-4ff0-91a8-4165cc1e3451
md"
###### The Turing models share the data of the Stan programs, including their `transformed data`, in a `DogsData` struct, and `dogs_post` computes Stan's generated quantities `p`, `log_lik` and `y_rep` from the draws (see notebook 21.01).
"


# ╔═╡ f59ff3a6-74df-451b-a299-440e10fa986e
# the dogs data and models of chapter 21
begin
	# The data of the Stan programs and their transformed data: the numbers of previous
	# shocks (prev_shock) and avoidances (prev_avoid) before each trial, time centered
	# at tbar = 13.5, and the outcomes of trials 2..T_obs (those in the likelihood).
	struct DogsData
		J::Int
		T::Int
		T_obs::Int
		y::Matrix{Int}                # J × T, 1 = shock
		Y::Matrix{Float64}            # J × (T_obs - 1): y[:, 2:T_obs]
		PS::Matrix{Float64}           # J × T, prev_shock
		PA::Matrix{Float64}           # J × T, prev_avoid
		tc::Vector{Float64}           # t - tbar, t = 1..T
	end
	function DogsData(y::AbstractMatrix{<:Integer}, T_obs::Integer = size(y, 2))
		J, T = size(y)
		PS, PA = zeros(J, T), zeros(J, T)
		for t in 2:T
			PS[:, t] = PS[:, t - 1] .+ y[:, t - 1]
			PA[:, t] = PA[:, t - 1] .+ 1 .- y[:, t - 1]
		end
		DogsData(J, T, T_obs, Matrix{Int}(y), Float64.(y[:, 2:T_obs]), PS, PA, collect((1:T) .- 13.5))
	end
	DogsData(data::NamedTuple) = DogsData(data.y, data.T_obs)
	# the trials in the likelihood
	obs_trials(d::DogsData) = 2:d.T_obs
	# sums of Bernoulli log probabilities: bernoulli_logit_sum and bernoulli_log_sum of BayesianWorkflow.jl
	# Stan's student_t(3, 0, 2.5) priors, for means and for scales
	t3_prior = LocationScale(0.0, 2.5, TDist(3))
	half_t3_prior = truncated(t3_prior; lower = 0)
	nuts_rd = NUTS(1000, 0.8; adtype = AutoReverseDiff(; compile = true))
	# simulate the dogs of the logarithmic model trial by trial, given each dog's a and b
	function simulate_dogs(a, b, T; rng)
		y = zeros(Int, length(a), T)
		for j in eachindex(a)
			ps, pa = 0, 0
			y[j, 1] = 1
			for t in 2:T
				ps += y[j, t - 1]
				pa += 1 - y[j, t - 1]
				y[j, t] = rand(rng) < a[j]^ps * b[j]^pa
			end
		end
		y
	end
end;

# ╔═╡ d8ae3121-bd4a-4642-8999-10dfeff26126
dogs = DogsData(dogs_data);

# ╔═╡ 9d847672-ee83-4e15-af34-040e82f08b7b
md"""
**Model 0h**, hierarchical logistic regression.

###### The Stan program (`stan_dogs_m0h`):
```stan
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real Intercept;
  real beta;
  vector<lower=0>[2] sd_dog;
  cholesky_factor_corr[2] L;
  matrix[2, J] z;
}
transformed parameters {
  matrix[J, 2] r = (diag_pre_multiply(sd_dog, L) * z)';
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = inv_logit(Intercept + r[j, 1] + (beta + r[j, 2]) * (t - tbar));
  real lprior = student_t_lpdf(Intercept | 3, 0, 2.5) + normal_lpdf(beta | 0, 1)
                + student_t_lpdf(sd_dog | 3, 0, 2.5) + lkj_corr_cholesky_lpdf(L | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real cor_dog = L[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
```
###### The Turing translation (as in notebook 21.01): `cholesky_factor_corr[2] L` with its prior is `LKJCholesky(2, 1)`.
"""

# ╔═╡ b63bc6ff-3d08-43c0-b64b-1daeeb9c5bcc
begin
	function m0h_eta(d, θ, ts)
		(; Intercept, beta, sd_dog, L, z) = θ
		r1 = sd_dog[1] .* z[1, :]
		r2 = sd_dog[2] .* (L[2, 1] .* z[1, :] .+ L[2, 2] .* z[2, :])
		(Intercept .+ r1) .+ (beta .+ r2) .* d.tc[ts]'
	end
	@model function dogs_m0h(d)
		Intercept ~ t3_prior
		beta ~ Normal(0, 1)
		sd_dog ~ filldist(half_t3_prior, 2)
		L ~ LKJCholesky(2, 1)
		z ~ filldist(Normal(0, 1), 2, d.J)
		# y ~ bernoulli_logit(eta)
		@addlogprob! bernoulli_logit_sum(d.Y, m0h_eta(d, (; Intercept, beta, sd_dog, L = L.L, z), obs_trials(d)))
	end
	dogs_p(::typeof(dogs_m0h), d, θ) = logistic.(m0h_eta(d, θ, 1:d.T))
	dogs_gq(::typeof(dogs_m0h), d, θ) = (cor_dog = θ.L[2, 1], lprior = logpdf(t3_prior, θ.Intercept) +
		logpdf(Normal(0, 1), θ.beta) + sum(x -> logpdf(t3_prior, x), θ.sd_dog) + log(1 / 2))
end;


# ╔═╡ 44263631-fc3d-4dd8-8044-a034e64fb521
md"""
**Model 4**, hierarchical two-parameter logarithmic model (with the transposed product of `dogs_5.stan`, see notebook 21.01).

###### The Stan program (`stan_dogs_m4`):
```stan
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  vector[2] mu_logit_ab;
  vector<lower=0>[2] sigma_logit_ab;
  cholesky_factor_corr[2] L_logit_ab;
  matrix[J, 2] z;
}
transformed parameters {
  matrix[J, 2] logit_ab = rep_vector(1, J) * mu_logit_ab' + z * diag_pre_multiply(sigma_logit_ab, L_logit_ab)';
  vector[J] a = inv_logit(logit_ab[, 1]);
  vector[J] b = inv_logit(logit_ab[, 2]);
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a[j]^prev_shock[j, t] * b[j]^prev_avoid[j, t];
  real lprior = student_t_lpdf(mu_logit_ab | 3, 0, 2.5) + student_t_lpdf(sigma_logit_ab | 3, 0, 2.5)
                + lkj_corr_cholesky_lpdf(L_logit_ab | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real rho_logit_ab = L_logit_ab[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    real ps = 0;
    real pa = 0;
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      ps += y_rep[j, t - 1];
      pa += 1 - y_rep[j, t - 1];
      y_rep[j, t] = bernoulli_rng(a[j]^ps * b[j]^pa);
    }
  }
}
```
###### The Turing translation (as in notebook 21.01):
"""

# ╔═╡ 170a26aa-fd78-47e0-81e6-9654a3af9b07
begin
	function m4_logit_ab(θ)
		(; mu_logit_ab, sigma_logit_ab, L, z) = θ
		logit_a = mu_logit_ab[1] .+ sigma_logit_ab[1] .* z[:, 1]
		logit_b = mu_logit_ab[2] .+ sigma_logit_ab[2] .* (L[2, 1] .* z[:, 1] .+ L[2, 2] .* z[:, 2])
		(logit_a, logit_b)
	end
	function m4_logp(d, θ, ts)
		logit_a, logit_b = m4_logit_ab(θ)
		(.-log1pexp.(.-logit_a)) .* d.PS[:, ts] .+ (.-log1pexp.(.-logit_b)) .* d.PA[:, ts]
	end
	@model function dogs_m4(d)
		mu_logit_ab ~ filldist(t3_prior, 2)
		sigma_logit_ab ~ filldist(half_t3_prior, 2)
		L ~ LKJCholesky(2, 1)
		z ~ filldist(Normal(0, 1), d.J, 2)
		# y ~ bernoulli(p)
		@addlogprob! bernoulli_log_sum(d.Y, m4_logp(d, (; mu_logit_ab, sigma_logit_ab, L = L.L, z), obs_trials(d)))
	end
	dogs_p(::typeof(dogs_m4), d, θ) = exp.(m4_logp(d, θ, 1:d.T))
	function dogs_gq(::typeof(dogs_m4), d, θ)
		logit_a, logit_b = m4_logit_ab(θ)
		(rho_logit_ab = θ.L[2, 1], a = logistic.(logit_a), b = logistic.(logit_b),
		 lprior = sum(x -> logpdf(t3_prior, x), θ.mu_logit_ab) + sum(x -> logpdf(t3_prior, x), θ.sigma_logit_ab) + log(1 / 2))
	end
	function dogs_yrep(::typeof(dogs_m4), d, θ, p, rng)
		logit_a, logit_b = m4_logit_ab(θ)
		simulate_dogs(logistic.(logit_a), logistic.(logit_b), d.T; rng)
	end
end;


# ╔═╡ c4625b86-fcdf-4915-a050-03f60bacbf03
# the draws with Stan's generated quantities (in its own cell: it calls the model cells, which use the cell above)
begin
	# Stan's generated quantities, from one draw θ (a NamedTuple of the parameters): each model
	# has a method of `dogs_p(model, d, θ)` (the J × T matrix of shock probabilities p) and of
	# `dogs_gq(model, d, θ)` (a NamedTuple of the other quantities); y_rep is drawn from p, or
	# trial by trial by `dogs_yrep` for the logarithmic models.
	dogs_yrep(model, d, θ, p, rng) = (y = Int.(rand(rng, size(p)...) .< p); y[:, 1] .= 1; y)
	# the draws with the generated quantities as columns named as in the Stan fit:
	# those of `dogs_gq` and, with `trials = true`, p.j.t, log_lik.j.(t - 1) and y_rep.j.t
	function dogs_post(chn, model, d; rng = Xoshiro(1), trials = true)
		post = posterior_df(chn)
		θs = draws_nt(chn)
		J, T = d.J, d.T
		for (k, v) in pairs(dogs_gq(model, d, first(θs)))
			vals = [dogs_gq(model, d, θ)[k] for θ in θs]
			if v isa Real
				post[!, string(k)] = vals
			else
				for j in eachindex(v)
					post[!, "$k.$j"] = [x[j] for x in vals]
				end
			end
		end
		trials || return post
		P = Array{Float64}(undef, length(θs), J, T)
		LL = Array{Float64}(undef, length(θs), J, T - 1)
		YR = Array{Float64}(undef, length(θs), J, T)
		for (s, θ) in enumerate(θs)
			p = dogs_p(model, d, θ)
			P[s, :, :] = p
			LL[s, :, :] = d.y[:, 2:T] .* log.(p[:, 2:T]) .+ (1 .- d.y[:, 2:T]) .* log1p.(.-p[:, 2:T])
			YR[s, :, :] = dogs_yrep(model, d, θ, p, rng)
		end
		for t in 1:T, j in 1:J
			post[!, "p.$j.$t"] = P[:, j, t]
		end
		for t in 1:(T - 1), j in 1:J
			post[!, "log_lik.$j.$t"] = LL[:, j, t]
		end
		for t in 1:T, j in 1:J
			post[!, "y_rep.$j.$t"] = YR[:, j, t]
		end
		post
	end
end;


# ╔═╡ b8f2d5b8-cd49-4615-b6ef-7d2fec9fdb8e
begin
	chn_m0h = turing_sample(dogs_m0h(dogs); rng = Xoshiro(1234), sampler = nuts_rd)
	chn_m4 = turing_sample(dogs_m4(dogs); rng = Xoshiro(1234), sampler = nuts_rd)
	post_m0h = dogs_post(chn_m0h, dogs_m0h, dogs)
	post_m4 = dogs_post(chn_m4, dogs_m4, dogs)
end;


# ╔═╡ d354b33b-c2e5-4adc-9f5b-8fb7fc00fc83
["m0h" => sampler_summary(chn_m0h), "m4" => sampler_summary(chn_m4)]

# ╔═╡ 399d9f25-ff81-4d55-a5fa-e7623d06df3f
md" #### Figure 21.5: posterior predictive check with the mean number of switches between shocks and avoidances."

# ╔═╡ 80c98c43-9ad4-4032-8dec-707b9ef97775
begin
	mean_switches(y) = mean(sum(abs.(diff(y; dims = 2)); dims = 2))
	let f = Figure(; size = (1000, 330))
		for (c, (label, post)) in enumerate([("Model 0h: hier. logit", post_m0h), ("Model 4: hier. log", post_m4)])
			Y = yrep_array(post, J, T)
			ax = Axis(f[1, c]; title = label, xlabel = "mean number of switches")
			hideydecorations!(ax)
			hist!(ax, [mean_switches(Y[s, :, :]) for s in 1:size(Y, 1)]; bins = 30, color = :lightblue, label = "T(yrep)")
			vlines!(ax, mean_switches(shock); color = :darkblue, linewidth = 3, label = "T(y)")
			axislegend(ax)
		end
		f
	end
end

# ╔═╡ ce5abff7-c095-4233-ba33-7182b749be81
md"
Neither model shows more structure in time than the data have.

#### Figure 21.6: shock probabilities for the first 9 dogs (median and 95% interval), with the data.
"

# ╔═╡ 1136666d-5a81-4df3-ba3c-517cb91b7228
let
	f = Figure(; size = (1000, 800))
	for (c, (label, post, color)) in enumerate([("Model 0h", post_m0h, :steelblue), ("Model 4", post_m4, :darkorange)])
		for j in 1:9
			ax = Axis(f[(j - 1) ÷ 3 + 1, (j - 1) % 3 + 1]; title = "dog $j", yticks = [0, 1])
			P = Matrix(post[:, ["p.$j.$t" for t in 1:T]])
			band!(ax, 1:T, [quantile(c, 0.025) for c in eachcol(P)], [quantile(c, 0.975) for c in eachcol(P)]; color = (color, 0.3))
			lines!(ax, 1:T, vec(median(P; dims = 1)); color, label = label)
			c == 2 && scatter!(ax, 1:T, shock[j, :]; color = :black, markersize = 5)
			j == 1 && c == 2 && axislegend(ax; position = :rt, labelsize = 10)
		end
	end
	f
end

# ╔═╡ fd59c88b-37ea-4375-a7a3-f4a505bd1560
md"
The biggest difference is at trial 2, and the logarithmic model has a bigger drop after the first avoidance; the differences are small.

#### Figure 21.7: PAV-adjusted calibration of the LOO predictive probabilities of a shock.
"

# ╔═╡ f5152427-7697-4e20-b62c-073b90a324ed
begin
	y_obs = vec(shock[:, 2:T])             # dog fastest, trials 2..T, as obs_names
	time_obs = repeat(2:T; inner = J)
	loo_epred(post) = vec(sum(psis_weights(loglik_matrix(post, J, T))[1] .* p_matrix(post, J, T); dims = 1))
	epred_0h, epred_4 = loo_epred(post_m0h), loo_epred(post_m4)
	let f = Figure(; size = (1000, 480))
		for (c, (label, e)) in enumerate([("Model 0h", epred_0h), ("Model 4", epred_4)])
			reliability_diagram!(Axis(f[1, c]; title = label, xlabel = "Predicted (LOO)", ylabel = "Conditional event probabilities", aspect = 1), e, y_obs .== 1)
		end
		f
	end
end

# ╔═╡ 2fa5eaae-0ffb-450b-977c-c1a52ee8b8d9
md"
Both are well calibrated; no difference appears.

#### Figure 21.8: PAV-adjusted residuals against time.

The PAV-recalibrated probabilities minus the predicted probabilities, with a 90% band from resampling the outcomes under the predicted probabilities (smoothed over time), as in the `ppc_pava_residual` function of `dogs.R`.
"

# ╔═╡ 7a13442a-a203-4bee-9aca-73497f645545
function pava_residual!(ax, y, epred, x; nsim = 1000, prob = 0.9, bw = 1.0, rng = Xoshiro(1))
	o = sortperm(epred)
	cep = similar(epred); cep[o] = pav(y[o])
	sims = reduce(hcat, [let c = similar(epred); c[o] = pav(rand(rng, length(o)) .< epred[o]); c end for _ in 1:nsim])
	lo = [quantile(r, (1 - prob) / 2) for r in eachrow(sims)] .- epred
	hi = [quantile(r, (1 + prob) / 2) for r in eachrow(sims)] .- epred
	# smooth the band over x with a Gaussian kernel
	xs = sort(unique(x))
	K = [pdf(Normal(xi, bw), xj) for xi in xs, xj in x]
	K ./= sum(K; dims = 2)
	band!(ax, xs, K * lo, K * hi; color = (:steelblue, 0.25))
	hlines!(ax, 0; color = (:black, 0.3))
	inside = lo .<= cep .- epred .<= hi
	scatter!(ax, x .+ 0.3 .* (rand(rng, length(x)) .- 0.5), cep .- epred; color = ifelse.(inside, :steelblue, :red), markersize = 4)
	ax
end;

# ╔═╡ 83371539-4dc7-4fdc-90b8-cb67326a1842
let f = Figure(; size = (1000, 380))
	for (c, (label, e)) in enumerate([("Model 0h: hier. logit", epred_0h), ("Model 4: hier. log", epred_4)])
		pava_residual!(Axis(f[1, c]; title = label, xlabel = "Time", ylabel = "PAVA residual"), y_obs, e, Float64.(time_obs))
	end
	f
end

# ╔═╡ aa719c85-21b6-4e67-bfcd-91c6c1ed8bf6
md"
No big difference in the residuals between the two models.

#### Figure 21.9: power-scaling prior and likelihood sensitivity.

The change of the posterior mean between ``\alpha = 0.8`` and 1.25 in posterior sds (a simpler measure than `priorsense`'s CJS gradient, see notebook 08.05).
"

# ╔═╡ 492c89cf-0d48-4203-8207-171622cc8ea3
ps_sensitivity = let
	function ps_table(post, vars, label)
		ll = vec(sum(loglik_matrix(post, J, T); dims = 2))
		shift(x, lr) = (sum(importance_weights(0.25 .* lr)[1] .* x) - sum(importance_weights(-0.2 .* lr)[1] .* x)) / std(x)
		DataFrame([(model = label, variable = v, prior = round(shift(post[:, v], post.lprior); digits = 3),
			likelihood = round(shift(post[:, v], ll); digits = 3)) for v in vars])
	end
	vcat(ps_table(post_m0h, ["Intercept", "beta", "sd_dog.1", "sd_dog.2", "cor_dog"], "Model 0h"),
		ps_table(post_m4, ["mu_logit_ab.1", "mu_logit_ab.2", "sigma_logit_ab.1", "sigma_logit_ab.2", "rho_logit_ab"], "Model 4"))
end

# ╔═╡ a1b050b6-60ba-4bc6-97ba-d10ea4b53eda
md"
The prior sensitivity is small for all parameters and smaller than the likelihood sensitivity: the data are informative and the posterior is not sensitive to the particular weak priors.

### Leave-future-out cross validation

The data are sequential, so we also predict each trial ``t = 5, \dots, 25`` for all dogs from fits to the trials before it (21 fits per model, as in `dogs.R`). The pointwise values are the log predictive densities of the 30 dogs' outcomes at each trial.

###### In the Turing version the 42 fits run one after another (the CmdStan notebook runs 4 at a time), each with 4 chains of 250 draws after warmup instead of 1000, to keep the run time of the notebook reasonable; 1000 draws are plenty for the mean of the predictive density.
"

# ╔═╡ 730a7cee-1361-4417-8c9c-2507f92e1c8a
begin
	function lfo(model)
		map(5:T) do t
			d = DogsData(shock, t - 1)
			chn = turing_sample(model(d); ndraws = 250, rng = Xoshiro(1234), sampler = nuts_rd)
			ll = map(draws_nt(chn)) do θ
				p = dogs_p(model, d, θ)[:, t]
				sum(shock[:, t] .* log.(p) .+ (1 .- shock[:, t]) .* log1p.(.-p))
			end
			maximum(ll) + log(mean(exp.(ll .- maximum(ll))))
		end
	end
	t_lfo = @elapsed begin
		lfo_0h = lfo(dogs_m0h)
		lfo_4 = lfo(dogs_m4)
	end
	(seconds = round(t_lfo), comparison = loo_compare(["bfit_4" => lfo_4, "bfit_0h" => lfo_0h]))
end


# ╔═╡ 04ea356d-cfbc-4ccc-a717-5a5f3660fc44
md"
The book: bfit_0h ``-2.2`` (se 3.4) relative to bfit_4; here ``-2.0`` (se 3.8), the CmdStan notebook ``-0.6`` (se 3.5). There is no practical difference in predicting the future either.
"

# ╔═╡ feed4655-dfbd-4cb8-aa9c-003442e52275
md" ### Comparison with Stan.

###### The two Stan programs fitted to all data, run with CmdStan.jl, and both posteriors side by side for the parameters and the transformed parameters and generated quantities that are not per trial (the leave-future-out fits are not repeated with Stan). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 2fb20a2c-aaef-4985-9cba-5e92b50857e9
stan_dogs_m0h = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real Intercept;
  real beta;
  vector<lower=0>[2] sd_dog;
  cholesky_factor_corr[2] L;
  matrix[2, J] z;
}
transformed parameters {
  matrix[J, 2] r = (diag_pre_multiply(sd_dog, L) * z)';
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = inv_logit(Intercept + r[j, 1] + (beta + r[j, 2]) * (t - tbar));
  real lprior = student_t_lpdf(Intercept | 3, 0, 2.5) + normal_lpdf(beta | 0, 1)
                + student_t_lpdf(sd_dog | 3, 0, 2.5) + lkj_corr_cholesky_lpdf(L | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real cor_dog = L[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ 0a59bec9-6ed3-44d8-9535-2cce245779f6
stan_dogs_m4 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  vector[2] mu_logit_ab;
  vector<lower=0>[2] sigma_logit_ab;
  cholesky_factor_corr[2] L_logit_ab;
  matrix[J, 2] z;
}
transformed parameters {
  matrix[J, 2] logit_ab = rep_vector(1, J) * mu_logit_ab' + z * diag_pre_multiply(sigma_logit_ab, L_logit_ab)';
  vector[J] a = inv_logit(logit_ab[, 1]);
  vector[J] b = inv_logit(logit_ab[, 2]);
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a[j]^prev_shock[j, t] * b[j]^prev_avoid[j, t];
  real lprior = student_t_lpdf(mu_logit_ab | 3, 0, 2.5) + student_t_lpdf(sigma_logit_ab | 3, 0, 2.5)
                + lkj_corr_cholesky_lpdf(L_logit_ab | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real rho_logit_ab = L_logit_ab[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    real ps = 0;
    real pa = 0;
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      ps += y_rep[j, t - 1];
      pa += 1 - y_rep[j, t - 1];
      y_rep[j, t] = bernoulli_rng(a[j]^ps * b[j]^pa);
    }
  }
}
";

# ╔═╡ 7d2b0ef6-6a15-49eb-94f0-710384079752
# Set to true to fit the Stan models and compare them with the Turing results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 66cfde35-b896-49da-80f4-4065a34c99ec
if compare_stan
	using CmdStan
end

# ╔═╡ c0d761b7-9d04-49dd-ac4b-1284c360f393
if compare_stan
	begin
		res_m0h = compare_with_stan("dogs_m0h", stan_dogs_m0h, dogs_data, post_m0h; seed = 1234,
			params = [:Intercept, :beta, :sd_dog, :cor_dog, :lprior])
		res_m4 = compare_with_stan("dogs_m4", stan_dogs_m4, dogs_data, post_m4; seed = 1234,
			params = [:mu_logit_ab, :sigma_logit_ab, :rho_logit_ab, :a, :b, :lprior])
		stan_comparison = vcat(res_m0h.comparison, res_m4.comparison; cols = :union)
	end
end

# ╔═╡ 5c243748-5c68-4a9f-ac11-0e6887fa9507
if compare_stan
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ e9256365-535d-4fcf-a692-c2a24ec67f86
md" ###### Elapsed times in seconds: `turing_s` is the Turing run (4 chains one after another, including Julia's compilation of the model on its first run), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `turing_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ fe4a80f2-ed31-4a37-8b53-95e1cd06b225
if compare_stan
	stan_timing = DataFrame([res_m0h.timing, res_m4.timing])
end

# ╔═╡ Cell order:
# ╠═c5c0caf5-6f39-4ffe-a221-01a4e836d1ca
# ╠═43c40dc7-6c92-4389-bb48-171b7502f8e7
# ╠═319aa648-a7b0-4b38-97d6-629e0dbe78d7
# ╟─197c549e-5c4d-4f94-bc39-8b127ec83da4
# ╟─5931d4c4-b254-4c6f-a0c1-5c9862c3563a
# ╠═4264a4b4-eb4e-4464-91cb-80fc9d309976
# ╟─1a4196aa-8189-4a24-bbf4-eec3ed0be9e1
# ╠═5db136e5-bcd5-4d2e-85ff-55bb6fe96f6d
# ╠═82e0d764-26b6-46d6-896c-b09da1e554ef
# ╟─e0c0ddda-6652-4ff0-91a8-4165cc1e3451
# ╠═f59ff3a6-74df-451b-a299-440e10fa986e
# ╠═c4625b86-fcdf-4915-a050-03f60bacbf03
# ╠═d8ae3121-bd4a-4642-8999-10dfeff26126
# ╟─9d847672-ee83-4e15-af34-040e82f08b7b
# ╠═b63bc6ff-3d08-43c0-b64b-1daeeb9c5bcc
# ╟─44263631-fc3d-4dd8-8044-a034e64fb521
# ╠═170a26aa-fd78-47e0-81e6-9654a3af9b07
# ╠═b8f2d5b8-cd49-4615-b6ef-7d2fec9fdb8e
# ╠═d354b33b-c2e5-4adc-9f5b-8fb7fc00fc83
# ╟─399d9f25-ff81-4d55-a5fa-e7623d06df3f
# ╠═80c98c43-9ad4-4032-8dec-707b9ef97775
# ╟─ce5abff7-c095-4233-ba33-7182b749be81
# ╠═1136666d-5a81-4df3-ba3c-517cb91b7228
# ╟─fd59c88b-37ea-4375-a7a3-f4a505bd1560
# ╠═f5152427-7697-4e20-b62c-073b90a324ed
# ╟─2fa5eaae-0ffb-450b-977c-c1a52ee8b8d9
# ╠═7a13442a-a203-4bee-9aca-73497f645545
# ╠═83371539-4dc7-4fdc-90b8-cb67326a1842
# ╟─aa719c85-21b6-4e67-bfcd-91c6c1ed8bf6
# ╠═492c89cf-0d48-4203-8207-171622cc8ea3
# ╟─a1b050b6-60ba-4bc6-97ba-d10ea4b53eda
# ╠═730a7cee-1361-4417-8c9c-2507f92e1c8a
# ╟─04ea356d-cfbc-4ccc-a717-5a5f3660fc44
# ╟─feed4655-dfbd-4cb8-aa9c-003442e52275
# ╠═2fb20a2c-aaef-4985-9cba-5e92b50857e9
# ╠═0a59bec9-6ed3-44d8-9535-2cce245779f6
# ╠═7d2b0ef6-6a15-49eb-94f0-710384079752
# ╠═66cfde35-b896-49da-80f4-4065a34c99ec
# ╠═c0d761b7-9d04-49dd-ac4b-1284c360f393
# ╠═5c243748-5c68-4a9f-ac11-0e6887fa9507
# ╟─e9256365-535d-4fcf-a692-c2a24ec67f86
# ╠═fe4a80f2-ed31-4a37-8b53-95e1cd06b225
