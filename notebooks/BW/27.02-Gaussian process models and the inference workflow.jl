### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ e6bd37e6-b34c-58d0-bc74-e737d5a37514
using Pkg

# ╔═╡ 2dbc45a4-8322-5ac2-aea7-e46a39b50cb1
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ 0f9a492f-e634-5939-8378-2ef523a3ae33
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflowTuringPlutoSupport
end

# ╔═╡ 6409e280-099a-567e-9921-d4beb60619cd
md" ## Chapter 27.3-27.4 - Model building, time-series decomposition for birthdays: Gaussian processes and the inference workflow."

# ╔═╡ 0cfab07e-ba03-5c4b-9600-89414f0738ad
md" ##### Set page layout for notebook."

# ╔═╡ d11c8f6a-27df-5d36-8138-678b7f59a267
notebook_layout()

# ╔═╡ ffbf0103-bcd2-5f38-92ff-5965e7dd50ef
md"""
Gaussian processes with Hilbert space basis function approximations model the slow trend and the yearly pattern. In the CmdStan notebook model 1 is fitted with optimization, the Laplace approximation, short MCMC runs, and Pathfinder, and Pathfinder initializes the short MCMC runs of models 2-4. Here the Stan programs (the book's `gpbf*.stan`) are translated to Turing.jl models; optimization and the Laplace approximation are done with Optim.jl, and draws from the Laplace approximation take the place of Pathfinder (see the workflow helpers below). The Stan programs themselves run in the comparison section at the end.
"""


# ╔═╡ a3d2e85b-b75f-59d5-b1bb-447ce0e16bb4
begin
	births = CSV.read(bw_datadir("birthdays", "births_usa_1969.csv"), DataFrame)
	births.relative = births.births ./ mean(births.births) .* 100     # relative number of births (%)
	births.t = 1969 .+ (births.id .- 0.5) ./ 365.25                   # time in years, for plotting
	y_births = log.(births.relative)
	ysd = std(y_births)
	xsd = std(births.id)
	# floating special days (as in the book's code)
	memorial_days = findall((births.month .== 5) .& (births.day_of_week .== 1) .& (births.day .>= 25))
	labor_days = let d = findall((births.month .== 9) .& (births.day_of_week .== 1) .& (births.day .<= 7)); [d; d .+ 1] end
	thanksgiving_days = let d = findall((births.month .== 11) .& (births.day_of_week .== 4) .& (22 .<= births.day .<= 28)); [d; d .+ 1] end
	(days = nrow(births), years = extrema(births.year), mean_births_per_day = round(mean(births.births)))
end

# ╔═╡ 9853ce95-9909-55e8-9249-a43829dafadc
begin
	weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
	# day_of_year2: 1 March = 61 every year (day 60 is 29 February)
	month_starts = [1, 32, 61, 92, 122, 153, 183, 214, 245, 275, 306, 336]
	month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
	doy_axis(f; kw...) = Axis(f; xticks = (month_starts, month_names), xlabel = "Day of year", kw...)
	dow_axis(f; kw...) = Axis(f; xticks = (1:7, weekdays), xlabel = "Day of week", kw...)
	special_days = [(1, "New year"), (45, "Valentine's day"), (60, "Leap day"), (92, "April 1st"),
		(186, "Independence day"), (305, "Halloween"), (360, "Christmas")]
	thirteenths = month_starts .+ 12
end;

# ╔═╡ cef635b6-fd9b-518a-b515-f55d4db9981a
begin
	data_1 = (x = Float64.(births.id), y = y_births, N = nrow(births), c_f1 = 1.5, M_f1 = 20)
	data_2 = merge(data_1, (J_f2 = 20,))
	data_3 = merge(data_2, (day_of_week = births.day_of_week,))
	data_4 = merge(data_3, (c_g3 = 1.5, M_g3 = 5))
	data_6 = merge(data_3, (day_of_year = births.day_of_year2,))
	data_7 = merge(data_6, (; memorial_days, labor_days, thanksgiving_days))
	data_8 = merge(data_7, (c_g3 = 1.5, M_g3 = 5))
	data_5 = merge(data_4, (day_of_year = births.day_of_year2, scale_global = 0.1))
	data_8rhs = merge(data_8, (scale_global = 0.1,))
end;

# ╔═╡ 2178d5cc-ab17-517e-9aa2-0c8feee89d1d
md"""
#### The Turing translation of the Gaussian process models.

All Stan programs of this chapter (`gpbf1.stan` to `gpbf8rhs.stan`) share one structure: on the standardized scale, ``y_n \sim \text{normal}(\mu_n, \sigma)`` with
``\mu = \Phi_{f_1} (s_{f_1} \circ \beta_{f_1}) + \Phi_{f_2} (s_{f_2} \circ \beta_{f_2}) + \text{intercept}``, the basis functions ``\Phi`` of the Hilbert space approximations (`PHI`, `PHI_periodic`), the square roots of the spectral densities ``s`` (`diagSPD_EQ`, `diagSPD_periodic`), and an `intercept` vector built from the day-of-week effects (times ``\exp(g_3(t))`` in models 4, 5 and 8), the day-of-year effects and the floating special days. The Turing model is shown below each Stan program, with Stan's names; the code that they share is here:

* The functions of `gpbasisfun_functions.stan` are written out in Julia. Stan's `log_modified_bessel_first_kind(j, a)` (in `diagSPD_periodic`) is computed as `log(besselix(j, a)) + a`; for large ``a`` (very short periodic length scales, visited during warmup) `besselix` fails, and its asymptotic expansion is used.
* `births_data` does the `transformed data` block; its keyword arguments select the components of each program.
* When the model has no ``g_3`` (models 1-3, 6 and 7) the mean is linear in all coefficients, ``\mu = L\beta``, and the likelihood only needs ``L^TL``, ``L^Ty`` and ``y^Ty`` (`gram_loglik`): a gradient takes a matrix-vector product instead of a pass over the data. With ``g_3`` (models 4, 5 and 8) `g3_loglik` takes one pass over the data.
* The models have up to 815 parameters and posteriors that need long NUTS trajectories, so they are sampled with ReverseDiff (with a compiled tape). Two functions get their own gradient rule (`ReverseDiff.@grad`): `g3_loglik`, because ReverseDiff's tape of the indexing of the 7305 days is slow, and `diagSPD_periodic`, because ReverseDiff has no rule for `besselix`. The models do not change; the gradient is checked against ForwardDiff (which does not use these rules) below.
* `gp_gq` gives the generated quantities of a draw, and `gp_loglik` the pointwise log likelihood for PSIS-LOO.
* Model 5 uses Stan's `multiplier` for ``\beta_{f_4}``: it is sampled as ``z_{f_4} \sim \text{normal}(0, 1)``, with ``\beta_{f_4} = \text{scale} \cdot z_{f_4}`` added to the draws.
"""


# ╔═╡ 87cf0952-0535-5f45-bf15-c6b2046ce631
# The functions of gpbasisfun_functions.stan
begin
	const SF = Distributions.SpecialFunctions
	using BayesianWorkflowTuringPlutoSupport: ForwardDiff, ReverseDiff
	using BayesianWorkflowTuringPlutoSupport.ReverseDiff: TrackedArray, TrackedReal
	# log(besselix(j, a)) = log(I_j(a)) - a and its derivative with respect to a. For large a
	# besselix fails (AMOS error), and the asymptotic expansion of I_j is used.
	function log_besselix_d(j, a::Float64)
		if a < 1000
			b = SF.besselix(j, a)
			log(b), (SF.besselix(j - 1, a) + SF.besselix(j + 1, a)) / (2b) - 1
		else
			μ = 4j^2
			S, dS, c = 1.0, 0.0, 1.0
			for k in 1:12
				c *= -(μ - (2k - 1)^2) / (k * 8a)
				S += c
				dS -= k * c / a
			end
			-0.5 * log(2π * a) + log(S), -0.5 / a + dS / S
		end
	end
	log_besselix(j, a::Float64) = first(log_besselix_d(j, a))
	function log_besselix(j, a::ForwardDiff.Dual{T}) where {T}           # for the ForwardDiff check
		v, d = log_besselix_d(j, ForwardDiff.value(a))
		ForwardDiff.Dual{T}(v, d * ForwardDiff.partials(a))
	end
	function diagSPD_periodic(alpha, rho, J)
		a = 1 / rho^2
		q = [alpha * sqrt(2 * exp(log_besselix(j, a))) for j in 1:J]   # exp(log(alpha) + 0.5 * (log(2) - a + log(I_j(a))))
		[q; q]
	end
	# its gradient rule: ds/dalpha = s / alpha and ds/drho = s / 2 * d log(besselix(j, a))/da * da/drho
	diagSPD_periodic(alpha::TrackedReal, rho::TrackedReal, J) = ReverseDiff.track(diagSPD_periodic, alpha, rho, J)
	BayesianWorkflowTuringPlutoSupport.ReverseDiff.@grad function diagSPD_periodic(alpha, rho, J)
		# read the current values in both passes: a compiled tape is used for every draw
		vals() = ReverseDiff.value.((alpha, rho))
		function back(Δ)
			α, ρ = vals()
			s = diagSPD_periodic(α, ρ, J)
			d = [last(log_besselix_d(j, 1 / ρ^2)) for j in 1:J]
			(dot(Δ, s) / α, dot(Δ, s .* [d; d]) / 2 * (-2 / ρ^3), nothing)
		end
		diagSPD_periodic(vals()..., J), back
	end
end;


# ╔═╡ 1555089c-2f74-5a40-bab3-95688ceccde5
# The transformed data, the likelihood and the generated quantities of gpbf1.stan - gpbf8rhs.stan
begin
	"""
	    births_data(data; intercept = false, J_f2 = 0, M_g3 = 0, dow = false, doy = false, floats = false)

	The transformed data of the Stan programs for the data of the CmdStan notebook (`data_1`, ...):
	`intercept` (model 1 only), `J_f2 > 0` the periodic GP f2, `dow` the day-of-week effects, `M_g3 > 0`
	their time-varying magnitude exp(g3), `doy` the day-of-year effects, `floats` the floating special days.
	"""
	function births_data(d; intercept = false, J_f2 = 0, M_g3 = 0, dow = false, doy = false, floats = false)
		x, y = d.x, d.y
		N = length(y)
		xn = (x .- mean(x)) ./ std(x)
		yn = (y .- mean(y)) ./ std(y)
		L_f1 = d.c_f1 * maximum(xn)
		P = PHI(d.M_f1, L_f1, xn)
		J_f2 > 0 && (P = [P PHI_periodic(J_f2, 2π / (365.25 / std(x)), xn)])
		L_g3 = M_g3 > 0 ? d.c_g3 * maximum(xn) : 1.0
		G = M_g3 > 0 ? PHI(M_g3, L_g3, xn) : zeros(N, 0)
		mask = ones(N)                       # 0 on the floating special days, which overrule the other effects
		fl = floats ? [d.memorial_days, d.labor_days, d.thanksgiving_days] : Vector{Int}[]
		for v in fl
			mask[v] .= 0
		end
		# without g3 the mean is linear in β = [s_f1 .* beta_f1; s_f2 .* beta_f2; intercept; beta_f3; beta_f4; beta_f5]:
		# yn ~ normal(L * β, sigma), and |yn - Lβ|² = yn'yn - 2β'L'yn + β'(L'L)β
		if M_g3 == 0
			L = copy(P)
			intercept && (L = [L ones(N)])
			dow && (L = [L [mask[n] * (d.day_of_week[n] == k) for n in 1:N, k in 2:7]])
			doy && (L = [L [mask[n] * (d.day_of_year[n] == k) for n in 1:N, k in 1:366]])
			floats && (L = [L [n in v ? 1.0 : 0.0 for n in 1:N, v in fl]])
			gram, Lty = L' * L, L' * yn
		else
			gram, Lty = zeros(0, 0), zeros(0)
		end
		(; N, y, yn, ymean = mean(y), ysd = std(y), xsd = std(x), PHI_f = P, PHI_g3 = G, d.M_f1, J_f2, M_g3, L_f1, L_g3,
			dow = dow ? d.day_of_week : ones(Int, N), doy = doy ? d.day_of_year : ones(Int, N), mask, floats = fl,
			gram, Lty, yty = dot(yn, yn))
	end

	# the likelihood of the models without g3, yn ~ normal(L * β, sigma)
	gram_loglik(β, sigma, m) = -m.N * log(sigma) - (m.yty - 2 * dot(m.Lty, β) + dot(β, m.gram * β)) / (2 * sigma^2)

	# the mean of the models with g3; w = [s_f1 .* beta_f1; s_f2 .* beta_f2], u = s_g3 .* beta_g3.
	# The floating days overrule day_of_week and day_of_year
	function g3_mean(w, u, beta_f3, beta_f4, beta_f5, m)
		fdow = [0; beta_f3]                  # Monday effect set to 0
		mu = m.PHI_f * w .+ m.mask .* (exp.(m.PHI_g3 * u) .* fdow[m.dow] .+ beta_f4[m.doy])
		for (k, v) in enumerate(m.floats)
			mu[v] .+= beta_f5[k]
		end
		mu
	end
	function g3_loglik(w, u, beta_f3, beta_f4, beta_f5, sigma, m)
		r = m.yn .- g3_mean(w, u, beta_f3, beta_f4, beta_f5, m)
		-m.N * log(sigma) - dot(r, r) / (2 * sigma^2)
	end
	# its gradient with respect to the first six arguments
	function g3_loglik_grad(w, u, beta_f3, beta_f4, beta_f5, sigma, m)
		fdow, eg3 = [0; beta_f3], exp.(m.PHI_g3 * u)
		r = m.yn .- g3_mean(w, u, beta_f3, beta_f4, beta_f5, m)
		gr = r ./ sigma^2                                  # d loglik / d mu
		gfdow, gu, gf4 = zeros(7), zeros(m.N), zeros(366)
		for n in eachindex(gr)
			gi = gr[n] * m.mask[n]
			gfdow[m.dow[n]] += gi * eg3[n]
			gu[n] = gi * fdow[m.dow[n]] * eg3[n]
			gf4[m.doy[n]] += gi
		end
		(m.PHI_f' * gr, m.PHI_g3' * gu, gfdow[2:7], gf4, [sum(view(gr, v)) for v in m.floats],
			-m.N / sigma + dot(r, r) / sigma^3)
	end
	g3_loglik(w::TrackedArray, u::TrackedArray, beta_f3, beta_f4, beta_f5, sigma, m) =
		ReverseDiff.track(g3_loglik, w, u, beta_f3, beta_f4, beta_f5, sigma, m)
	BayesianWorkflowTuringPlutoSupport.ReverseDiff.@grad function g3_loglik(w, u, beta_f3, beta_f4, beta_f5, sigma, m)
		args = (w, u, beta_f3, beta_f4, beta_f5, sigma)
		vals() = ReverseDiff.value.(args)
		# (model 4 has no day-of-year and floating-day effects: constants, without a gradient)
		back(Δ) = (map((a, g) -> ReverseDiff.istracked(a) ? Δ * g : nothing, args, g3_loglik_grad(vals()..., m))..., nothing)
		g3_loglik(vals()..., m), back
	end

	# the regularized horseshoe scales of beta_f4
	function rhs_scale(tau, lambda, caux, hs)
		c2 = hs.slab_scale^2 * caux
		sqrt.(c2 .* lambda .^ 2 ./ (c2 .+ tau^2 .* lambda .^ 2)) .* tau
	end

	# the generated quantities of one draw, on the scale of y: f, f1, f2, f3 and f_day_of_week
	function gp_gq(m, θ)
		s1 = diagSPD_EQ(θ.sigma_f1, θ.lengthscale_f1, m.L_f1, m.M_f1) .* θ.beta_f1
		s2 = m.J_f2 > 0 ? diagSPD_periodic(θ.sigma_f2, θ.lengthscale_f2, m.J_f2) .* θ.beta_f2 : zeros(0)
		u = m.M_g3 > 0 ? diagSPD_EQ(θ.sigma_g3, θ.lengthscale_g3, m.L_g3, m.M_g3) .* θ.beta_g3 : zeros(0)
		beta_f3 = haskey(θ, :beta_f3) ? θ.beta_f3 : zeros(6)
		beta_f4 = haskey(θ, :beta_f4) ? θ.beta_f4 :
			haskey(θ, :z_f4) ? rhs_scale(θ.tau_f4, θ.lambda_f4, θ.caux_f4, m.hs) .* θ.z_f4 : zeros(366)
		beta_f5 = haskey(θ, :beta_f5) ? θ.beta_f5 : zeros(0)
		f = g3_mean([s1; s2], u, beta_f3, beta_f4, beta_f5, m)
		haskey(θ, :intercept) && (f = f .+ θ.intercept)
		f_day_of_week = [0; beta_f3] .* m.ysd
		(f = f .* m.ysd .+ m.ymean, f1 = m.PHI_f[:, 1:m.M_f1] * s1 .* m.ysd, f2 = m.PHI_f[:, m.M_f1+1:end] * s2 .* m.ysd,
			f3 = exp.(m.PHI_g3 * u) .* f_day_of_week[m.dow], f_day_of_week)
	end
	gp_loglik(m, θ) = logpdf.(Normal.(gp_gq(m, θ).f, θ.sigma * m.ysd), m.y)
	nuts_rd(warmup, δ = 0.8) = NUTS(warmup, δ; adtype = AutoReverseDiff(; compile = true))
	# one BLAS thread: the products are small, and the machine may be busy
	BLAS.set_num_threads(1)
end;


# ╔═╡ afa5b64e-4b4d-537c-b519-de3f46f244d9
md"""
###### The workflow helpers. Optimization, the Laplace approximation, Pathfinder and the short MCMC runs of the CmdStan notebook are CmdStan methods; their Turing-side versions:

* `gp_mode(model)`: L-BFGS (Optim.jl) on the unconstrained scale, with the log Jacobian (CmdStan's `Optimize(jacobian = true)`), from uniform(-0.1, 0.1) starting values (`init = 0.1`).
* `gp_laplace(model)`: the normal approximation at that mode on the unconstrained scale (covariance from the Hessian, by central differences of the gradient), its draws transformed back, and the Pareto ``\hat{k}`` of the ratios ``p/q`` (CmdStan's `Laplace`).
* Pathfinder has no counterpart in this project. Its role in the CmdStan notebook, starting points for the short MCMC runs, is played by draws from `gp_laplace` (`gp_inits`); when the Hessian at the mode is not negative definite, all chains start at the mode.
* `short_mcmc(model, inits)`: one chain per starting point (`nothing`: uniform(-2, 2) on the unconstrained scale, as Stan's default), 100 draws after 100 warmup iterations.
* `runs(chn)` counts divergent transitions and trees that reached the maximum depth (10, as in Stan).
"""


# ╔═╡ 0c442f0d-9229-5709-bd23-3e8377cae69a
begin
	import Optim
	const DP = Turing.DynamicPPL
	const LDP = DP.LogDensityProblems
	# the log density on the unconstrained scale, with the log Jacobian, and its gradient
	unconstrained(model; adtype = AutoReverseDiff(; compile = true)) =
		DP.LogDensityFunction(model, DP.getlogjoint_internal, DP.LinkAll(); adtype)
	# the parameters (a NamedTuple) of a point on the unconstrained scale
	constrained(ℓ, x) = NamedTuple(Symbol(string(k)) => v for (k, v) in pairs(DP.ParamsWithStats(x, ℓ).params))
	function gp_mode(model; iterations = 1000, rng = Xoshiro(1))
		ℓ = unconstrained(model)
		f(x) = -LDP.logdensity(ℓ, x)
		g!(G, x) = (G .= .-LDP.logdensity_and_gradient(ℓ, x)[2])
		x0 = 0.2 .* rand(rng, LDP.dimension(ℓ)) .- 0.1
		res = Optim.optimize(f, g!, x0, Optim.LBFGS(), Optim.Options(; iterations))
		x̂ = Optim.minimizer(res)
		(x = x̂, θ = constrained(ℓ, x̂), converged = Optim.converged(res), ℓ)
	end
	function gp_laplace(model; ndraws = 400, rng = Xoshiro(1), h = 1e-5)
		S = BayesianWorkflowTuringPlutoSupport
		(; x, θ, converged, ℓ) = gp_mode(model; rng)
		grad(z) = copy(LDP.logdensity_and_gradient(ℓ, z)[2])
		d = length(x)
		H = reduce(hcat, [(grad(x .+ h .* (1:d .== i)) .- grad(x .- h .* (1:d .== i))) ./ 2h for i in 1:d])
		P = Symmetric(-(H + H') / 2)
		isposdef(P) || return (; mode = θ, converged, posdef = false)
		q = MvNormal(x, Symmetric(inv(P)))
		X = rand(rng, q, ndraws)
		lp = [LDP.logdensity(ℓ, z) for z in eachcol(X)]
		θs = [constrained(ℓ, collect(z)) for z in eachcol(X)]
		post = DataFrame(permutedims(reduce(hcat, S.flat_values.(θs))), S.flat_names(θ))
		(; mode = θ, converged, posdef = true, post, draws = θs, pareto_k = importance_weights(lp .- logpdf(q, X))[2])
	end
	# starting points for 4 chains: draws of the Laplace approximation, or the mode
	function gp_inits(model; rng = Xoshiro(1))
		la = gp_laplace(model; ndraws = 4, rng)
		la.posdef ? la.draws : fill(la.mode, 4)
	end
	short_mcmc(model, inits; seed = 1, ndraws = 100, sampler = nuts_rd(100)) =
		turing_sample(model; init = [isnothing(i) ? InitFromUniform(-2.0, 2.0) : i for i in inits], nchains = length(inits),
			rng = Xoshiro(seed), ndraws, sampler)
	runs(chn) = (divergent = sum(divergences(chn)), treedepth_hits = sum(treedepth_hits(chn)), draws = size(chn, 1) * size(chn, 3))
	gsummary(chn, vars) = filter(row -> row.parameters in vars, turing_summary(chn))
	hyper(chn) = filter(row -> any(p -> startswith(row.parameters, p), ("sigma", "lengthscale", "nu", "tau", "caux")), turing_summary(chn))
	# the posterior means of the generated quantities
	function gp_means(m, chn)
		gqs = [gp_gq(m, θ) for θ in draws_nt(chn)]
		NamedTuple(k => mean(getfield.(gqs, k)) for k in keys(first(gqs)))
	end
	elpd(m, chn) = psisloo(permutedims(reduce(hcat, [gp_loglik(m, θ) for θ in draws_nt(chn)])))
	function data_and_fit(f_mean; title = "")
		f = Figure(; size = (1000, 350))
		ax = Axis(f[1, 1]; title, xlabel = "Date", ylabel = "Relative number of births")
		scatter!(ax, births.t, births.relative; color = (:black, 0.3), markersize = 2)
		lines!(ax, births.t, exp.(f_mean); color = :steelblue, linewidth = 2)
		f
	end
end;


# ╔═╡ 8cabeb82-43b8-55c5-bb81-04aa31266f15
md"
### Model 1: slow trend.

``f(t) = \text{intercept} + f_1(t)``, with ``f_1`` a Gaussian process with exponentiated quadratic covariance, approximated with ``m_1 = 20`` basis functions. Time and log(births) are standardized inside the program.
"

# ╔═╡ a05924e8-ef01-5043-beda-f5d9a84a7a99
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf1`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
}
parameters {
  real intercept;               // 
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  intercept ~ normal(0, 1);
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, .5);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, intercept, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (intercept + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ 31505cb8-ff23-5f4c-ae16-89cff1d891af
begin
	@model function gpbf1(m)
		intercept ~ Normal(0, 1)
		beta_f1 ~ filldist(Normal(0, 1), m.M_f1)
		lengthscale_f1 ~ LogNormal(log(700 / m.xsd), 1)
		sigma_f1 ~ truncated(Normal(0, 0.5); lower = 0)
		sigma ~ truncated(Normal(0, 0.5); lower = 0)
		β = vcat(diagSPD_EQ(sigma_f1, lengthscale_f1, m.L_f1, m.M_f1) .* beta_f1,
			intercept .* ones(1))
		@addlogprob! gram_loglik(β, sigma, m)
	end
	m_1 = births_data(data_1; intercept = true)
end;


# ╔═╡ aec79fae-e4f4-51b2-8862-f2506322c354
md" ###### The gradient of ReverseDiff with these rules against ForwardDiff, at a random point on the unconstrained scale (largest differences of the log density and of the gradient, relative to the largest gradient element):"


# ╔═╡ 32e974a5-89a9-5c26-b7cb-6dafb45c64f7
function gradient_check(model; rng = Xoshiro(1))
	ℓ, ℓ_fd = unconstrained(model), unconstrained(model; adtype = AutoForwardDiff())
	x = 0.3 .* randn(rng, LDP.dimension(ℓ))
	(lp, G), (lp_fd, G_fd) = LDP.logdensity_and_gradient(ℓ, x), LDP.logdensity_and_gradient(ℓ_fd, x)
	(parameters = length(x), diff_logdensity = abs(lp - lp_fd), max_rel_diff_gradient = maximum(abs, G .- G_fd) / maximum(abs, G_fd))
end


# ╔═╡ e2df0222-0dbf-547b-b0ce-76c110dea163
gradient_check(gpbf1(m_1))


# ╔═╡ 84bf599d-a7a9-597f-aac9-dfa46c276e47
begin
	pars_1 = ["intercept", "sigma_f1", "lengthscale_f1", "sigma"]
	la_1 = gp_laplace(gpbf1(m_1); ndraws = 400, rng = Xoshiro(1))
	mode_1 = la_1.mode
	NamedTuple(Symbol(p) => round(getfield(mode_1, Symbol(p)); digits = 3) for p in pars_1)
end


# ╔═╡ 494083c8-45e6-5052-bb46-76fa3e44e6f9
md"
Book: intercept -0.06, ``\sigma_{f_1}`` 1.1, length scale 0.18 and ``\sigma`` 0.8. ``\sigma^2_{f_1} + \sigma^2 > 1`` for standardized data: the mode is not a perfect summary. The length scale is about ``0.18 \cdot`` sd(day) days:
"

# ╔═╡ ef092cca-7106-5345-9284-73c515c9af84
(lengthscale_days = round(mode_1.lengthscale_f1 * xsd),)

# ╔═╡ 6f484ea3-cf2d-5349-bb0f-adf14b320d42
data_and_fit(gp_gq(m_1, mode_1).f; title = "Optimization, model 1")

# ╔═╡ 7cdf2ea5-6326-53c8-b1a5-f192bc9fdff8
md"
Figure 27.8. The Laplace approximation at this mode (400 draws), and the Pareto ``\hat{k}`` of the ratios ``p/q``:
"

# ╔═╡ 35e4dffe-24dd-5084-afd4-edc098044eb6
(summary = DataFrame(name = pars_1, mean = [mean(la_1.post[:, p]) for p in pars_1], sd = [std(la_1.post[:, p]) for p in pars_1],
	q5 = [quantile(la_1.post[:, p], 0.05) for p in pars_1], q95 = [quantile(la_1.post[:, p], 0.95) for p in pars_1]),
 pareto_k = la_1.pareto_k)

# ╔═╡ 557150ca-497b-56bf-bc36-f61b8c51990f
md"
Book: ``\hat{k}`` 1.0. Above 0.7, importance sampling cannot correct the normal approximation.

#### Short MCMC runs.

With the default initial values (uniform(-2, 2) on the unconstrained scale), some chains may get stuck in a mode with a large length scale and a large residual sd, \"depending on the random seed and luck\". Four seeds:
"

# ╔═╡ b6844d25-fbdd-584d-a024-f300a804874f
short_1 = [let fit = short_mcmc(gpbf1(m_1), fill(nothing, 4); seed)
		s = gsummary(fit, pars_1)
		(seed = seed, max_rhat = round(maximum(s.rhat); digits = 2), sigma_f1 = round(s.mean[s.parameters .== "sigma_f1"][1]; digits = 2),
			sigma = round(s.mean[s.parameters .== "sigma"][1]; digits = 3), fit = fit)
	end for seed in 1:4];


# ╔═╡ 28e203c0-d56b-5651-955d-9e087443189e
DataFrame([(; r.seed, r.max_rhat, r.sigma_f1, r.sigma) for r in short_1])

# ╔═╡ 71f5815f-ed1a-5568-b5a5-16ff2ef2f791
let
	r = short_1[argmax([r.max_rhat for r in short_1])]
	d = posterior_df(r.fit)
	n = size(r.fit, 1)
	f = Figure(; size = (1000, 500))
	for (i, p) in enumerate(pars_1)
		ax = Axis(f[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; title = p, xlabel = i > 2 ? "Draw" : "")
		for c in 1:4
			lines!(ax, d[(c - 1) * n + 1:c * n, p]; label = "chain $c")
		end
		i == 2 && axislegend(ax; position = :rt)
	end
	Label(f[0, 1:2], "Seed $(r.seed)"; font = :bold)
	f
end


# ╔═╡ 3642db66-cbe5-51ce-95a5-2b22e1a3b915
md"
Figure 27.9: trace plots for the seed with the largest ``\hat{R}``. If all four seeds mix well, the plot shows well-mixed chains.

#### Instead of Pathfinder: draws from the Laplace approximation.

The CmdStan notebook runs Pathfinder (10 paths, 400 draws; Pareto ``\hat{k}`` 1.1, book 0.94; book means 0.05, 0.92, 0.22 and 0.81) and starts the short MCMC runs at its draws. Here the chains start at four draws of the Laplace approximation above (``\hat{k}`` as shown there), with these hyperparameters:
"

# ╔═╡ c055cae0-1f0b-56f7-8df1-48568dd65271
inits_1 = la_1.draws[1:4];

# ╔═╡ 91ad8b81-a0ab-5877-9d3a-617ddd3420b1
DataFrame([NamedTuple(Symbol(p) => getfield(θ, Symbol(p)) for p in pars_1) for θ in inits_1])

# ╔═╡ 0a5e2b51-d475-5b10-9c6a-21919883b396
md" ###### Short MCMC runs (100 draws in each of 4 chains) from these starting points:"

# ╔═╡ c028d3e1-0aa7-5392-8928-934c6e39fe79
begin
	fit_1 = short_mcmc(gpbf1(m_1), inits_1)
	post_1 = posterior_df(fit_1)
	gm_1 = gp_means(m_1, fit_1)
	(summary = gsummary(fit_1, pars_1), runs = runs(fit_1),
		lengthscale_days = round(mean(post_1.lengthscale_f1) * xsd), sigma2_sum = round(mean(post_1.sigma_f1)^2 + mean(post_1.sigma)^2; digits = 2))
end


# ╔═╡ 05ec26d2-ba0c-5861-81a4-08ce0da9a267
md"
Book: ``\sigma_{f_1}`` 0.58, length scale 0.23 (about 485 days), ``\sigma`` 0.81, and ``\sigma_{f_1}^2 + \sigma^2 \approx 1``.
"

# ╔═╡ 9cefb7f5-6386-5eef-8f2f-514c4b784804
data_and_fit(gm_1.f; title = "Short MCMC, model 1")

# ╔═╡ 45437a3e-3fba-53d4-a436-a031d9573692
md"Figure 27.10."

# ╔═╡ 82a4a404-d460-5209-bc3f-79f9e65bb4fd
let
	pars = names(post_1)
	f = Figure(; size = (900, 420))
	for (i, (stat, name)) in enumerate([(mean, "mean"), (std, "sd")])
		ax = Axis(f[1, i]; title = name, xlabel = "MCMC", ylabel = "Laplace approximation")
		x, y = [stat(post_1[:, p]) for p in pars], [stat(la_1.post[:, p]) for p in pars]
		ablines!(ax, 0, 1; color = :grey)
		scatter!(ax, x, y; color = :black)
	end
	f
end

# ╔═╡ b27ba018-5b2d-55bd-85f5-b5603164d2ae
md"
Figure 27.11, with the Laplace approximation in place of Pathfinder: its means and sds of all parameters against those of MCMC. In the book Pathfinder underestimates some sds, but it is good enough for initialization; the normal approximation at the mode does the same here.

The intercept is strongly correlated with the first basis function; the book drops it from the later models (`gpbf1b.stan`, the same model without the intercept):
"

# ╔═╡ a3e6de0e-fc8a-59fe-9bef-c8a20b140bfc
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf1b`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, 0.0, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ 67551957-62ea-5e8e-a6b0-bf6c23762db3
begin
	@model function gpbf1b(m)
		beta_f1 ~ filldist(Normal(0, 1), m.M_f1)
		lengthscale_f1 ~ LogNormal(log(700 / m.xsd), 1)
		sigma_f1 ~ truncated(Normal(0, 1); lower = 0)
		sigma ~ truncated(Normal(0, 0.5); lower = 0)
		β = diagSPD_EQ(sigma_f1, lengthscale_f1, m.L_f1, m.M_f1) .* beta_f1
		@addlogprob! gram_loglik(β, sigma, m)
	end
	m_1b = births_data(data_1)
end;


# ╔═╡ ff87f502-d161-5717-ab87-34981e77ea88
begin
	t_mcmc_1 = @elapsed short_mcmc(gpbf1(m_1), inits_1)
	inits_1b = gp_inits(gpbf1b(m_1b))
	t_mcmc_1b = @elapsed fit_1b = short_mcmc(gpbf1b(m_1b), inits_1b)
	post_1b = posterior_df(fit_1b)
	(seconds_with_intercept = round(t_mcmc_1; digits = 1), seconds_without = round(t_mcmc_1b; digits = 1), hyper = hyper(fit_1b))
end


# ╔═╡ ca1f402d-3202-5fb2-a0de-befe56af6658
md"
### Model 2: slow trend and yearly seasonal pattern.

``f_2`` is a periodic Gaussian process with period 365.25 days (20 basis-function pairs):
"

# ╔═╡ 7e9e7721-7681-5450-8a10-77c032821ec0
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf2`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     0.0,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma); 
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ b6ea0a59-dd8c-5ed1-9314-34d92e6247f8
begin
	@model function gpbf2(m)
		beta_f1 ~ filldist(Normal(0, 1), m.M_f1)
		beta_f2 ~ filldist(Normal(0, 1), 2 * m.J_f2)
		lengthscale_f1 ~ LogNormal(log(700 / m.xsd), 1)
		lengthscale_f2 ~ truncated(Normal(0, 0.1); lower = 0)
		sigma_f1 ~ truncated(Normal(0, 1); lower = 0)
		sigma_f2 ~ truncated(Normal(0, 1); lower = 0)
		sigma ~ truncated(Normal(0, 0.5); lower = 0)
		β = vcat(diagSPD_EQ(sigma_f1, lengthscale_f1, m.L_f1, m.M_f1) .* beta_f1,
			diagSPD_periodic(sigma_f2, lengthscale_f2, m.J_f2) .* beta_f2)
		@addlogprob! gram_loglik(β, sigma, m)
	end
	m_2 = births_data(data_2; J_f2 = 20)
end;


# ╔═╡ 51043a7b-c900-51d0-835a-e1e6e8b7ac85
begin
	inits_2 = gp_inits(gpbf2(m_2))
	fit_2 = short_mcmc(gpbf2(m_2), inits_2)
	post_2 = posterior_df(fit_2)
	gm_2 = gp_means(m_2, fit_2)
	(hyper = hyper(fit_2), runs = runs(fit_2), periodic_lengthscale_days = round(mean(post_2.lengthscale_f2) * 365.25),
		variance_f1 = round(mean(post_2.sigma_f1)^2; digits = 2), variance_f2 = round(mean(post_2.sigma_f2)^2; digits = 2))
end


# ╔═╡ 0005adc4-b98d-5093-8f02-7eca7020cc04
md"
Book: periodic length scale about 91 days; the slow trend and the yearly component explain about 36% and 8% of the variance.
"

# ╔═╡ ef1a26eb-5f68-5db9-a495-3a22ee374921
data_and_fit(gm_2.f; title = "Short MCMC, model 2")

# ╔═╡ c7fed7c8-da98-59cf-b2ba-9da1d1a21dbf
md"Figure 27.12."

# ╔═╡ 63737a2d-7d6c-54dd-aa25-14f0a601649d
md"
### Model 3: day-of-week effects.

``\beta_{\text{day of week}}``, with Monday as the reference:
"

# ╔═╡ c757a34f-bb7f-5a7c-8ac0-d71a9291823c
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf3`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array [N] int day_of_week;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week effect with Monday effect set to 0
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] intercept = 0.0 + f_day_of_week[day_of_week];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1 and f2
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // day of week effect with Monday effect set to 0
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] intercept = 0.0 + f_day_of_week_n[day_of_week];
    // functions scaled back to original scale
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + (intercept-0.0)*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ 5237301a-feb3-5673-907d-ed08d58e965e
begin
	@model function gpbf3(m)
		beta_f1 ~ filldist(Normal(0, 1), m.M_f1)
		beta_f2 ~ filldist(Normal(0, 1), 2 * m.J_f2)
		beta_f3 ~ filldist(Normal(0, 1), 6)
		lengthscale_f1 ~ LogNormal(log(700 / m.xsd), 1)
		lengthscale_f2 ~ truncated(Normal(0, 0.1); lower = 0)
		sigma_f1 ~ truncated(Normal(0, 1); lower = 0)
		sigma_f2 ~ truncated(Normal(0, 1); lower = 0)
		sigma ~ truncated(Normal(0, 0.5); lower = 0)
		β = vcat(diagSPD_EQ(sigma_f1, lengthscale_f1, m.L_f1, m.M_f1) .* beta_f1,
			diagSPD_periodic(sigma_f2, lengthscale_f2, m.J_f2) .* beta_f2, beta_f3)
		@addlogprob! gram_loglik(β, sigma, m)
	end
	m_3 = births_data(data_3; J_f2 = 20, dow = true)
end;


# ╔═╡ 7b15da91-8ec6-5a29-a495-fab19572f829
begin
	inits_3 = gp_inits(gpbf3(m_3))
	fit_3 = short_mcmc(gpbf3(m_3), inits_3)
	post_3 = posterior_df(fit_3)
	gm_3 = gp_means(m_3, fit_3)
	(summary = filter(r -> startswith(r.parameters, "sigma") || startswith(r.parameters, "lengthscale") || startswith(r.parameters, "beta_f3"),
		turing_summary(fit_3)), runs = runs(fit_3), explained = round(1 - mean(post_3.sigma)^2; digits = 2))
end


# ╔═╡ a8f1f90e-1bb5-5447-b361-3c0d894b5aa0
md"
Book: ``\beta_{f_3}`` 0.35, 0.13, 0.04, 0.17, -1.1, -1.5 (Tuesday to Sunday, on the standardized scale), ``\sigma`` 0.33, and 89% of the variance explained.
"

# ╔═╡ d023e773-1249-5a52-8539-fe783dc77582
let
	ymean = mean(y_births)
	f = Figure(; size = (1000, 650))
	ax = Axis(f[1, 1:2]; xlabel = "Date", ylabel = "Relative number of births", title = "Long-term trend")
	scatter!(ax, births.t, births.relative; color = (:black, 0.3), markersize = 2)
	lines!(ax, births.t, exp.(gm_3.f1 .+ ymean); color = :steelblue, linewidth = 2)
	ax2 = Axis(f[2, 1]; xticks = (1:7, weekdays), ylabel = "Relative number of births", title = "Day of week")
	a = combine(groupby(births, :day_of_week), :relative => mean => :m)
	scatter!(ax2, a.day_of_week, a.m; color = :black)
	dw = gm_3.f_day_of_week
	scatterlines!(ax2, 1:7, 100 .* exp.(dw .- mean(dw)); color = :steelblue)
	ax3 = doy_axis(f[2, 2]; ylabel = "Relative number of births", title = "Day of year")
	b = combine(groupby(births, :day_of_year2), :relative => mean => :m)
	scatter!(ax3, b.day_of_year2, b.m; color = :black, markersize = 4)
	f2d = [mean(gm_3.f2[births.day_of_year2 .== d]) for d in 1:366]
	lines!(ax3, 1:366, 100 .* exp.(f2d); color = :steelblue, linewidth = 2)
	f
end

# ╔═╡ e0ad812a-a248-5ec6-9063-adfaaa4e0267
md"
Figure 27.13: the long-term trend ``\exp(f_1(t))``, the day-of-week effects ``\exp(\beta - \bar\beta)``, and the day-of-year averages of ``\exp(f_2(t))``, with the corresponding data averages. The smooth ``f_2`` does not capture the special days.

### Model 4: day-of-week effects varying over time.

``\exp(g_3(t)) \beta_{\text{day of week}}``, with ``g_3`` a slowly varying Gaussian process (5 basis functions):
"

# ╔═╡ c7b53397-f90d-534c-8161-3540cd273862
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf4`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  real xmax = max(x);
  vector[N] x1 = x/xmax;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week effect with increasing magnitude (Monday set to 0)
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
  vector[N] intercept = 0.0 + exp(g3).*f_day_of_week[day_of_week];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] log_lik;
  {
    // spectral densities
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week effect with increasing magnitude (Monday set to 0)
    vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f3 = exp(g3).*f_day_of_week[day_of_week]*ysd;
    f_day_of_week = append_row(0, beta_f3)*ysd;
    f = f1 + f2 + f3 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ b21e7fc3-6150-593e-962f-1b93a40c4073
begin
	@model function gpbf4(m)
		beta_f1 ~ filldist(Normal(0, 1), m.M_f1)
		beta_f2 ~ filldist(Normal(0, 1), 2 * m.J_f2)
		beta_f3 ~ filldist(Normal(0, 1), 6)
		beta_g3 ~ filldist(Normal(0, 1), m.M_g3)
		lengthscale_f1 ~ LogNormal(log(700 / m.xsd), 1)
		lengthscale_f2 ~ truncated(Normal(0, 0.1); lower = 0)
		lengthscale_g3 ~ LogNormal(log(7000 / m.xsd), 1)
		sigma_f1 ~ truncated(Normal(0, 1); lower = 0)
		sigma_f2 ~ truncated(Normal(0, 1); lower = 0)
		sigma_g3 ~ truncated(Normal(0, 0.1); lower = 0)
		sigma ~ truncated(Normal(0, 0.5); lower = 0)
		w = vcat(diagSPD_EQ(sigma_f1, lengthscale_f1, m.L_f1, m.M_f1) .* beta_f1,
			diagSPD_periodic(sigma_f2, lengthscale_f2, m.J_f2) .* beta_f2)
		u = diagSPD_EQ(sigma_g3, lengthscale_g3, m.L_g3, m.M_g3) .* beta_g3
		@addlogprob! g3_loglik(w, u, beta_f3, zeros(366), zeros(0), sigma, m)
	end
	m_4 = births_data(data_4; J_f2 = 20, dow = true, M_g3 = 5)
end;


# ╔═╡ 7d7b1e1b-6ea8-594c-9817-4461fdf806c4
md" ###### The gradient check for this model, which uses the pass over the data instead of ``L^TL``:"

# ╔═╡ 08bef56d-efb9-5927-804f-53f81014524c
gradient_check(gpbf4(m_4))


# ╔═╡ 6db16054-e572-5384-9c6e-e603047046d9
begin
	inits_4 = gp_inits(gpbf4(m_4))
	fit_4 = short_mcmc(gpbf4(m_4), inits_4)
	post_4 = posterior_df(fit_4)
	gm_4 = gp_means(m_4, fit_4)
	(hyper = hyper(fit_4), runs = runs(fit_4), explained = round(1 - mean(post_4.sigma)^2; digits = 2))
end


# ╔═╡ 399daf19-4791-5ff0-a62f-a4462752c863
let
	f = Figure(; size = (1000, 350))
	ax = Axis(f[1, 1]; xlabel = "Date", ylabel = "exp(g₃(t) - g₃(0))", title = "Changing importance of the day-of-week effects")
	r = gm_4.f3 ./ gm_4.f_day_of_week[births.day_of_week]
	ok = births.day_of_week .!= 1     # Monday has effect 0
	lines!(ax, births.t[ok], r[ok] ./ r[findfirst(ok)]; color = :steelblue)
	f
end

# ╔═╡ 25fe38bc-40f2-57df-9da9-53d9057a980e
md"
The book does not show this plot; the effect grows over time, and the explained variance increases to 90%.
"

# ╔═╡ ce053ad5-1e6b-5396-9ca9-e460bc77aa48
md"
### PSIS-LOO for models 1-4 (short runs, 400 draws).
"

# ╔═╡ a968151d-e8b5-5893-9698-5bb557458358
loo_compare(["1" => elpd(m_1, fit_1)[2], "2" => elpd(m_2, fit_2)[2], "3" => elpd(m_3, fit_3)[2], "4" => elpd(m_4, fit_4)[2]])

# ╔═╡ df50e6e0-ae1d-5c53-9ef7-9f4fdc250920
md"
Each model improves the predictions by hundreds to thousands of points of elpd. Notebook 27.03 continues with models 5-8.
"

# ╔═╡ 90498774-fd91-5214-8e4b-66ca41fce060
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl as there (Pathfinder, then short runs of 100 warmup and 100 sampling iterations in each of 4 chains, initialized from the Pathfinder draws), and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it. Both sides are short runs (400 draws, the hyperparameters with bulk ESS of tens to a few hundred), so differences of the means of more than 0.1 posterior sds are expected from Monte Carlo error alone (the largest ``|z|`` is 0.19)."

# ╔═╡ c80eeb72-eac9-58a3-b06d-7c5ef36c7fc7
stan_gpbf1 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
}
parameters {
  real intercept;               // 
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  intercept ~ normal(0, 1);
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, .5);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, intercept, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (intercept + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ f5d81f38-4bf6-5a4b-af42-6a2d0a5adde3
stan_gpbf1b = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, 0.0, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 88dff843-ee4b-5dcf-9a04-678f5a108b93
stan_gpbf2 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     0.0,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma); 
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ b8fd2acd-05bb-5648-bcc4-11dcd009d94f
stan_gpbf3 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array [N] int day_of_week;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week effect with Monday effect set to 0
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] intercept = 0.0 + f_day_of_week[day_of_week];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1 and f2
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // day of week effect with Monday effect set to 0
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] intercept = 0.0 + f_day_of_week_n[day_of_week];
    // functions scaled back to original scale
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + (intercept-0.0)*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 984a6ac6-e97b-59b5-945d-074fda80c37e
stan_gpbf4 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  real xmax = max(x);
  vector[N] x1 = x/xmax;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week effect with increasing magnitude (Monday set to 0)
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
  vector[N] intercept = 0.0 + exp(g3).*f_day_of_week[day_of_week];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] log_lik;
  {
    // spectral densities
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week effect with increasing magnitude (Monday set to 0)
    vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f3 = exp(g3).*f_day_of_week[day_of_week]*ysd;
    f_day_of_week = append_row(0, beta_f3)*ysd;
    f = f1 + f2 + f3 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ e0cd551b-6adc-55c4-81d4-1f5e1b110be4
# Set to true to fit the Stan models and compare them with the Turing results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ ef399439-5467-5037-ac22-f1df5d8c80ec
if compare_stan
	using CmdStan
end

# ╔═╡ f61e0efb-6e95-560d-a87a-ff19b4065aa1
if compare_stan
	# as in the CmdStan notebook: Pathfinder (the book's settings), then the short run from its draws.
	# The Pathfinder run uses the executable that compare_with_stan builds (same name and program).
	function compare_short(name, code, data, post)
		pth = stan(StanModel(name * "s", code), Pathfinder(; num_paths = 10, num_draws = 40, num_psis_draws = 400,
			history_size = 50, max_lbfgs_iters = 100, psis_resample = false); data, seed = 1, init = 0.1)
		compare_with_stan(name, code, data, post; method = Sample(; num_warmup = 100, num_samples = 100), seed = 1, init = pth)
	end
	res_1 = compare_short("gpbf1", stan_gpbf1, data_1, post_1)
	res_1b = compare_short("gpbf1b", stan_gpbf1b, data_1, post_1b)
	res_2 = compare_short("gpbf2", stan_gpbf2, data_2, post_2)
	res_3 = compare_short("gpbf3", stan_gpbf3, data_3, post_3)
	res_4 = compare_short("gpbf4", stan_gpbf4, data_4, post_4)
	stan_comparison = vcat(res_1.comparison, res_1b.comparison, res_2.comparison, res_3.comparison, res_4.comparison; cols = :union)
	combine(groupby(stan_comparison, :model), :z => (z -> maximum(abs, z)) => :max_abs_z,
		[:parameters, :z] => ((p, z) -> p[argmax(abs.(z))]) => :at)
end

# ╔═╡ 953f67f7-e78e-5311-b5d3-9a97af377e7b
if compare_stan
	filter(r -> any(p -> startswith(r.parameters, p), ("sigma", "lengthscale", "intercept", "beta_f3")), stan_comparison)
end

# ╔═╡ 870bf067-c497-5c91-826a-3f45d903f745
md"
###### Elapsed times in seconds: `turing_s` for the Turing chains (run one after another; the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (chains in parallel), `stan_chains_s` Stan's own time of the chains, summed (the number to compare with `turing_s`), and `stan_compile_s` for compiling the Stan program. All are the short runs (100 warmup and 100 sampling iterations, Turing 115 warmup iterations); Pathfinder and the Laplace approximation are not included.
"

# ╔═╡ 9dbde072-e43f-5a9f-8ef1-fa892f098dc2
if compare_stan
	stan_timing = DataFrame([res_1.timing, res_1b.timing, res_2.timing, res_3.timing, res_4.timing])
end

# ╔═╡ Cell order:
# ╠═e6bd37e6-b34c-58d0-bc74-e737d5a37514
# ╠═2dbc45a4-8322-5ac2-aea7-e46a39b50cb1
# ╠═0f9a492f-e634-5939-8378-2ef523a3ae33
# ╟─6409e280-099a-567e-9921-d4beb60619cd
# ╟─0cfab07e-ba03-5c4b-9600-89414f0738ad
# ╠═d11c8f6a-27df-5d36-8138-678b7f59a267
# ╟─ffbf0103-bcd2-5f38-92ff-5965e7dd50ef
# ╠═a3d2e85b-b75f-59d5-b1bb-447ce0e16bb4
# ╠═9853ce95-9909-55e8-9249-a43829dafadc
# ╠═cef635b6-fd9b-518a-b515-f55d4db9981a
# ╟─2178d5cc-ab17-517e-9aa2-0c8feee89d1d
# ╠═87cf0952-0535-5f45-bf15-c6b2046ce631
# ╠═1555089c-2f74-5a40-bab3-95688ceccde5
# ╟─afa5b64e-4b4d-537c-b519-de3f46f244d9
# ╠═0c442f0d-9229-5709-bd23-3e8377cae69a
# ╟─8cabeb82-43b8-55c5-bb81-04aa31266f15
# ╟─a05924e8-ef01-5043-beda-f5d9a84a7a99
# ╠═31505cb8-ff23-5f4c-ae16-89cff1d891af
# ╟─aec79fae-e4f4-51b2-8862-f2506322c354
# ╠═32e974a5-89a9-5c26-b7cb-6dafb45c64f7
# ╠═e2df0222-0dbf-547b-b0ce-76c110dea163
# ╠═84bf599d-a7a9-597f-aac9-dfa46c276e47
# ╟─494083c8-45e6-5052-bb46-76fa3e44e6f9
# ╠═ef092cca-7106-5345-9284-73c515c9af84
# ╠═6f484ea3-cf2d-5349-bb0f-adf14b320d42
# ╟─7cdf2ea5-6326-53c8-b1a5-f192bc9fdff8
# ╠═35e4dffe-24dd-5084-afd4-edc098044eb6
# ╟─557150ca-497b-56bf-bc36-f61b8c51990f
# ╠═b6844d25-fbdd-584d-a024-f300a804874f
# ╠═28e203c0-d56b-5651-955d-9e087443189e
# ╠═71f5815f-ed1a-5568-b5a5-16ff2ef2f791
# ╟─3642db66-cbe5-51ce-95a5-2b22e1a3b915
# ╠═c055cae0-1f0b-56f7-8df1-48568dd65271
# ╠═91ad8b81-a0ab-5877-9d3a-617ddd3420b1
# ╟─0a5e2b51-d475-5b10-9c6a-21919883b396
# ╠═c028d3e1-0aa7-5392-8928-934c6e39fe79
# ╟─05ec26d2-ba0c-5861-81a4-08ce0da9a267
# ╠═9cefb7f5-6386-5eef-8f2f-514c4b784804
# ╟─45437a3e-3fba-53d4-a436-a031d9573692
# ╠═82a4a404-d460-5209-bc3f-79f9e65bb4fd
# ╟─b27ba018-5b2d-55bd-85f5-b5603164d2ae
# ╟─a3e6de0e-fc8a-59fe-9bef-c8a20b140bfc
# ╠═67551957-62ea-5e8e-a6b0-bf6c23762db3
# ╠═ff87f502-d161-5717-ab87-34981e77ea88
# ╟─ca1f402d-3202-5fb2-a0de-befe56af6658
# ╟─7e9e7721-7681-5450-8a10-77c032821ec0
# ╠═b6ea0a59-dd8c-5ed1-9314-34d92e6247f8
# ╠═51043a7b-c900-51d0-835a-e1e6e8b7ac85
# ╟─0005adc4-b98d-5093-8f02-7eca7020cc04
# ╠═ef1a26eb-5f68-5db9-a495-3a22ee374921
# ╟─c7fed7c8-da98-59cf-b2ba-9da1d1a21dbf
# ╟─63737a2d-7d6c-54dd-aa25-14f0a601649d
# ╟─c757a34f-bb7f-5a7c-8ac0-d71a9291823c
# ╠═5237301a-feb3-5673-907d-ed08d58e965e
# ╠═7b15da91-8ec6-5a29-a495-fab19572f829
# ╟─a8f1f90e-1bb5-5447-b361-3c0d894b5aa0
# ╠═d023e773-1249-5a52-8539-fe783dc77582
# ╟─e0ad812a-a248-5ec6-9063-adfaaa4e0267
# ╟─c7b53397-f90d-534c-8161-3540cd273862
# ╠═b21e7fc3-6150-593e-962f-1b93a40c4073
# ╟─7d7b1e1b-6ea8-594c-9817-4461fdf806c4
# ╠═08bef56d-efb9-5927-804f-53f81014524c
# ╠═6db16054-e572-5384-9c6e-e603047046d9
# ╠═399daf19-4791-5ff0-a62f-a4462752c863
# ╟─25fe38bc-40f2-57df-9da9-53d9057a980e
# ╟─ce053ad5-1e6b-5396-9ca9-e460bc77aa48
# ╠═a968151d-e8b5-5893-9698-5bb557458358
# ╟─df50e6e0-ae1d-5c53-9ef7-9f4fdc250920
# ╟─90498774-fd91-5214-8e4b-66ca41fce060
# ╠═c80eeb72-eac9-58a3-b06d-7c5ef36c7fc7
# ╠═f5d81f38-4bf6-5a4b-af42-6a2d0a5adde3
# ╠═88dff843-ee4b-5dcf-9a04-678f5a108b93
# ╠═b8fd2acd-05bb-5648-bcc4-11dcd009d94f
# ╠═984a6ac6-e97b-59b5-945d-074fda80c37e
# ╠═e0cd551b-6adc-55c4-81d4-1f5e1b110be4
# ╠═ef399439-5467-5037-ac22-f1df5d8c80ec
# ╠═f61e0efb-6e95-560d-a87a-ff19b4065aa1
# ╠═953f67f7-e78e-5311-b5d3-9a97af377e7b
# ╟─870bf067-c497-5c91-826a-3f45d903f745
# ╠═9dbde072-e43f-5a9f-8ef1-fa892f098dc2
