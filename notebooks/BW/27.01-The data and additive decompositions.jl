### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 4c97a348-129a-57d3-8b36-e2c65ad1b54b
using Pkg

# ╔═╡ 61325973-86ba-5c8e-8a9a-ec2099c4ca23
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))

# ╔═╡ e6703a89-99d1-5df1-8136-1c34f50e0545
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and Turing.jl
	using BayesianWorkflow, Turing
	using MCMCChains: Chains
end

# ╔═╡ 1f21d085-84cb-5ebd-bfe7-b049dd0235bf
md" ## Chapter 27.1-27.2 - Model building, time-series decomposition for birthdays: the data and additive decompositions."

# ╔═╡ 5cd8587c-ac8e-5e47-a467-fcf9e3ff6cbf
md" ##### Set page layout for notebook."

# ╔═╡ 0a5fa45b-62ab-5b48-ba0d-9080acda76b4
notebook_layout()

# ╔═╡ 4b95e9d4-5782-5c4b-825c-40e70855be55
md"""
The number of births each day in the United States, 1969-1988, shows a long-term trend, an annual cycle and a weekly pattern. Averages by day of week and day of year, and an additive multilevel model on the log scale, give a first decomposition. The Stan program of the CmdStan notebook is translated to a Turing.jl model; the Stan program itself runs in the comparison section at the end.
"""


# ╔═╡ 0b9dfe4b-077d-5b34-b297-be4934312cee
md" ### 27.1 From 30 days to 366."

# ╔═╡ 4863caf8-6dc8-5bd5-855d-d5ca0c834d56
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

# ╔═╡ 04cd12db-51c6-5668-b096-32ae45104626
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

# ╔═╡ 74d7063f-575c-59cb-a1ce-617e5268dfa5
colmeans(post, v, n) = [mean(post[:, "$v.$i"]) for i in 1:n]

# ╔═╡ a0fa514e-ad06-5a95-8dbd-b899c898be68
let
	f = Figure(; size = (1000, 350))
	ax = Axis(f[1, 1]; xlabel = "Year", ylabel = "Number of births")
	scatter!(ax, births.t, births.births; color = (:black, 0.4), markersize = 2)
	f
end

# ╔═╡ 9e05289c-2dd7-54da-9930-73827e55eea5
md"
Figure 27.2: births per day. There is a long-term trend, an annual cycle, and two clusters (weekdays and weekends).
"

# ╔═╡ 6df8035b-3add-54a3-8f65-dccadaea2fdf
md" ### 27.2 Additive decompositions."

# ╔═╡ ee0b2146-2e5f-5877-8850-9f95dd89b7ff
function averages!(f, d; label = nothing, color = :black)
	a = combine(groupby(d, :day_of_week), :relative => mean => :m)
	b = combine(groupby(d, :day_of_year2), :relative => mean => :m)
	scatterlines!(f.content[1], a.day_of_week, a.m ./ 100; color, label)
	lines!(f.content[2], b.day_of_year2, b.m ./ 100; color, label)
	f
end

# ╔═╡ 37ad75c8-1a70-56f1-9dbe-fdaf38f985e0
let
	f = Figure(; size = (1000, 350))
	dow_axis(f[1, 1]; title = "Days of week", ylabel = "Relative number of births", limits = (nothing, (0.8, 1.15)))
	doy_axis(f[1, 2]; title = "Days of year", ylabel = "Relative number of births", limits = (nothing, (0.8, 1.15)))
	averages!(f, births)
	colsize!(f.layout, 1, Relative(0.3))
	f
end

# ╔═╡ a353be7f-d98d-561c-8a27-879526262322
md"
Figure 27.3: average births by day of week and day of year, relative to the overall average.
"

# ╔═╡ 78b932ac-bb0a-53c8-b720-52d108e1a3c4
let
	f = Figure(; size = (1000, 350))
	dow_axis(f[1, 1]; title = "Days of week", ylabel = "Relative number of births", limits = (nothing, (0.8, 1.15)))
	doy_axis(f[1, 2]; title = "Days of year", ylabel = "Relative number of births", limits = (nothing, (0.8, 1.15)))
	averages!(f, filter(r -> r.year <= 1978, births); label = "1969-1978", color = :steelblue)
	averages!(f, filter(r -> r.year > 1978, births); label = "1979-1988", color = :red)
	axislegend(f.content[1]; position = :lb)
	colsize!(f.layout, 1, Relative(0.3))
	f
end

# ╔═╡ bb04bc18-8b24-57ff-b49f-dd6b76ea2b7e
md"
Figure 27.4: the same averages for the two decades. The variation is larger in the second decade, when induced and cesarean births were more common.
"

# ╔═╡ 4da52d6c-17a4-5733-9e82-42b39a14e550
md"""
#### An additive model on the log scale.

The book fits `stan_glmer(log(births) ~ (1 | day_of_year) + (1 | day_of_week) + (1 | year))`, which is not in the book's code. The CmdStan notebook writes it in Stan, with sum-to-zero group effects: with an unconstrained intercept and three sets of varying intercepts, its 4 chains mixed very poorly (``\hat{R}`` 1.5, 376 s), as in Section 12.3.

###### The Turing translation (cell below). Stan's `sum_to_zero_vector[K]` is a vector of ``K - 1`` free parameters `z` mapped to the ``K`` effects by `sum_to_zero(z)`, ``a = Hz``, with ``H`` the ``K \times (K - 1)`` Helmert matrix: its orthonormal columns sum to zero, as in Stan's isometric transform, so ``\sum a_i^2 = \sum z_i^2``. The prior `a ~ normal(0, sigma)` is evaluated on all ``K`` elements, as Stan does. The mean is linear in ``\beta = (\alpha, z_{doy}, z_{dow}, z_{year})``: ``\mu = L\beta``, with ``L`` the design matrix (an indicator of the day of year times ``H``, and so on). With ``N = 7305`` days and 391 coefficients the likelihood is computed from ``L^T L``, ``L^T y`` and ``y^T y`` (``\lVert y - L\beta \rVert^2 = y^Ty - 2\beta^T L^T y + \beta^T L^T L \beta``), added with `@addlogprob!`; these are a few matrix-vector products per gradient, for which ReverseDiff with a compiled tape is fast. `additive_post` adds the effects ``a`` to the draws, with Stan's names."""


# ╔═╡ 6fda2c95-288f-50b3-a533-c04bfcbbf0ca
md"""###### The Stan model of the CmdStan notebook (`stan_additive`):
```stan
// log(births) ~ (1 | day_of_year) + (1 | day_of_week) + (1 | year), as stan_glmer in the book,
// with sum-to-zero group effects so that the intercept is identified
data {
  int<lower=1> N;
  vector[N] y;                                  // log births
  array[N] int<lower=1, upper=366> day_of_year;
  array[N] int<lower=1, upper=7> day_of_week;
  int<lower=1> Y;
  array[N] int<lower=1, upper=Y> year;
}
parameters {
  real alpha;
  sum_to_zero_vector[366] a_doy;
  sum_to_zero_vector[7] a_dow;
  sum_to_zero_vector[Y] a_year;
  real<lower=0> sigma_doy;
  real<lower=0> sigma_dow;
  real<lower=0> sigma_year;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(mean(y), 2.5);
  a_doy ~ normal(0, sigma_doy);
  a_dow ~ normal(0, sigma_dow);
  a_year ~ normal(0, sigma_year);
  sigma_doy ~ exponential(1);
  sigma_dow ~ exponential(1);
  sigma_year ~ exponential(1);
  sigma ~ exponential(1);
  y ~ normal(alpha + a_doy[day_of_year] + a_dow[day_of_week] + a_year[year], sigma);
}
```"""

# ╔═╡ f23fc266-7222-5fae-bfab-07cb6ec44b64
begin
	# Helmert basis of the vectors of length K that sum to zero (orthonormal columns)
	function helmert(K)
		H = zeros(K, K - 1)
		for j in 1:K-1
			H[1:j, j] .= 1 / sqrt(j * (j + 1))
			H[j+1, j] = -j / sqrt(j * (j + 1))
		end
		H
	end
	# the data with the Helmert matrices for the 366, 7 and Y effects, and L'L, L'y and y'y
	function additive_matrices(d)
		H = (doy = helmert(366), dow = helmert(7), year = helmert(d.Y))
		L = [ones(d.N) H.doy[d.day_of_year, :] H.dow[d.day_of_week, :] H.year[d.year, :]]
		merge(d, (H = H, gram = L' * L, Lty = L' * d.y, yty = dot(d.y, d.y), mean_y = mean(d.y)))
	end
	@model function additive_births(d)
		alpha ~ Normal(d.mean_y, 2.5)
		sigma_doy ~ Exponential(1)
		sigma_dow ~ Exponential(1)
		sigma_year ~ Exponential(1)
		sigma ~ Exponential(1)
		# a ~ normal(0, sigma_a) for the K effects a = H z, with sum(a .^ 2) == sum(z .^ 2): normal
		# distributions of the K - 1 elements of z and one more factor 1 / sigma_a
		z_doy ~ filldist(Normal(0, sigma_doy), 365)
		z_dow ~ filldist(Normal(0, sigma_dow), 6)
		z_year ~ filldist(Normal(0, sigma_year), d.Y - 1)
		@addlogprob! -log(sigma_doy) - log(sigma_dow) - log(sigma_year)
		# y ~ normal(L * β, sigma)
		β = foldl(vcat, (alpha .* ones(1), z_doy, z_dow, z_year))      # (pairwise: one fast operation per vector)
		rr = d.yty - 2 * dot(d.Lty, β) + dot(β, d.gram * β)
		@addlogprob! -d.N * (log(sigma) + log(2π) / 2) - rr / (2 * sigma^2)
	end
	nuts_rd = NUTS(1000, 0.8; adtype = AutoReverseDiff(; compile = true))
	additive_data(r) = (N = length(r), y = log.(births.births[r]), day_of_year = births.day_of_year2[r],
		day_of_week = births.day_of_week[r], Y = length(unique(births.year[r])), year = births.year[r] .- minimum(births.year[r]) .+ 1)
	d_add = additive_matrices(additive_data(1:nrow(births)))
end;


# ╔═╡ 214de6b0-cb46-59a7-81c5-a82c36b98831
begin
	# the draws with the effects a = H z, named as in the Stan program
	function additive_post(chn, d)
		p = posterior_df(chn)
		post = select(p, :alpha)
		for (v, z, H) in (("a_doy", "z_doy", d.H.doy), ("a_dow", "z_dow", d.H.dow), ("a_year", "z_year", d.H.year))
			A = Matrix(p[:, [z * ".$i" for i in 1:size(H, 2)]]) * H'
			for i in axes(A, 2)
				post[!, "$v.$i"] = A[:, i]
			end
		end
		metadata!(hcat(post, select(p, r"^sigma")), "turing_elapsed", turing_elapsed(chn); style = :note)
	end
	# start at the mean of y: from a random point, the warmup takes long to find alpha (≈ 9.2)
	init_add(d) = (alpha = d.mean_y, z_doy = zeros(365), z_dow = zeros(6), z_year = zeros(d.Y - 1),
		sigma_doy = 0.1, sigma_dow = 0.1, sigma_year = 0.1, sigma = 0.1)
	chn_add = turing_sample(additive_births(d_add); sampler = nuts_rd, init = init_add(d_add), rng = Xoshiro(1))
	post_add = additive_post(chn_add, d_add)
	filter(r -> startswith(r.parameters, "sigma") || r.parameters == "alpha", turing_summary(chn_add))
end


# ╔═╡ 99ea6fc9-5ac3-5181-9aa7-3660e3ea35da
function effects!(f, p, years; color = :black, label = nothing)
	scatterlines!(f.content[1], years, exp.(colmeans(p, "a_year", length(years))); color, label)
	scatterlines!(f.content[2], 1:7, exp.(colmeans(p, "a_dow", 7)); color, label)
	lines!(f.content[3], 1:366, exp.(colmeans(p, "a_doy", 366)); color, label)
	f
end

# ╔═╡ 13a47e02-bd48-50a3-a511-af496bf82d49
function effects_figure()
	f = Figure(; size = (1000, 330))
	Axis(f[1, 1]; title = "Year effects", xlabel = "Year", ylabel = "Coefficient", limits = (nothing, (0.8, 1.15)))
	dow_axis(f[1, 2]; title = "Day of week effects", limits = (nothing, (0.8, 1.15)))
	doy_axis(f[1, 3]; title = "Day of year effects", limits = (nothing, (0.8, 1.15)))
	colsize!(f.layout, 3, Relative(0.45))
	f
end

# ╔═╡ 5bfb0dea-1609-5741-8beb-659d2738c2a1
effects!(effects_figure(), post_add, 1969:1988)

# ╔═╡ d74b1e91-0857-5553-ba47-e22794aa3342
md"
Figure 27.5: the multiplicative effects ``\exp(a)`` at the posterior means. The day-of-year effects are cleaner than the raw averages of Figure 27.3, because the day-of-week effects are accounted for.
"

# ╔═╡ e4530f05-f119-51b1-9ef1-b33439eb4e2b
begin
	first_half, second_half = findall(<=(1978), births.year), findall(>(1978), births.year)
	d_add_1, d_add_2 = additive_matrices(additive_data(first_half)), additive_matrices(additive_data(second_half))
	chn_add_1 = turing_sample(additive_births(d_add_1); sampler = nuts_rd, init = init_add(d_add_1), rng = Xoshiro(1))
	chn_add_2 = turing_sample(additive_births(d_add_2); sampler = nuts_rd, init = init_add(d_add_2), rng = Xoshiro(1))
	post_add_1, post_add_2 = additive_post(chn_add_1, d_add_1), additive_post(chn_add_2, d_add_2)
	let f = effects_figure()
		effects!(f, post_add_1, 1969:1978; color = :steelblue, label = "1969-1978")
		effects!(f, post_add_2, 1979:1988; color = :red, label = "1979-1988")
		axislegend(f.content[2]; position = :lb)
		f
	end
end


# ╔═╡ 0b9c81a3-3046-5001-9ec7-fc8c313c57e4
md"
Figure 27.6: the additive model fitted to each decade. The year effects are relative to the mean of each half, so they jump at the midpoint. The day-of-week and day-of-year effects are larger in the second decade.
"

# ╔═╡ 62c92c2e-ce1b-5055-b098-f730c12fed08
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for the three data sets, and both posteriors side by side (the effects ``a`` and the scales). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 15c0dbc4-f7c7-5f2b-9609-beaaf4877d8d
stan_additive = "
// log(births) ~ (1 | day_of_year) + (1 | day_of_week) + (1 | year), as stan_glmer in the book,
// with sum-to-zero group effects so that the intercept is identified
data {
  int<lower=1> N;
  vector[N] y;                                  // log births
  array[N] int<lower=1, upper=366> day_of_year;
  array[N] int<lower=1, upper=7> day_of_week;
  int<lower=1> Y;
  array[N] int<lower=1, upper=Y> year;
}
parameters {
  real alpha;
  sum_to_zero_vector[366] a_doy;
  sum_to_zero_vector[7] a_dow;
  sum_to_zero_vector[Y] a_year;
  real<lower=0> sigma_doy;
  real<lower=0> sigma_dow;
  real<lower=0> sigma_year;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(mean(y), 2.5);
  a_doy ~ normal(0, sigma_doy);
  a_dow ~ normal(0, sigma_dow);
  a_year ~ normal(0, sigma_year);
  sigma_doy ~ exponential(1);
  sigma_dow ~ exponential(1);
  sigma_year ~ exponential(1);
  sigma ~ exponential(1);
  y ~ normal(alpha + a_doy[day_of_year] + a_dow[day_of_week] + a_year[year], sigma);
}
";

# ╔═╡ e4fcbe1b-d2a8-5f17-b317-a0254549d94b
# Set to true to fit the Stan model and compare it with the Turing result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 6e676655-81bf-5c47-a0d3-08b3b19b2756
if compare_stan
	using CmdStan
end

# ╔═╡ cc2ebe03-4d05-5530-b4c4-8ab69446a867
if compare_stan
	res_add = compare_with_stan("births_additive", stan_additive, additive_data(1:nrow(births)), post_add; seed = 1)
	res_add_1 = compare_with_stan("births_additive_1969_1978", stan_additive, additive_data(first_half), post_add_1; seed = 1)
	res_add_2 = compare_with_stan("births_additive_1979_1988", stan_additive, additive_data(second_half), post_add_2; seed = 1)
	stan_comparison = vcat(res_add.comparison, res_add_1.comparison, res_add_2.comparison; cols = :union)
	sort(stan_comparison, :z, by = abs, rev = true)[1:10, :]
end

# ╔═╡ 7cd277eb-5bb0-5122-a579-83da030ad4cf
md"
###### Elapsed times in seconds: `turing_s` for the Turing chains (run one after another; the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (chains in parallel), `stan_chains_s` Stan's own time of the chains, summed (the number to compare with `turing_s`), and `stan_compile_s` for compiling the Stan program.
"

# ╔═╡ 7be55466-7b85-54d5-ab1e-5601ba360e95
if compare_stan
	stan_timing = DataFrame([res_add.timing, res_add_1.timing, res_add_2.timing])
end

# ╔═╡ Cell order:
# ╠═4c97a348-129a-57d3-8b36-e2c65ad1b54b
# ╠═61325973-86ba-5c8e-8a9a-ec2099c4ca23
# ╠═e6703a89-99d1-5df1-8136-1c34f50e0545
# ╟─1f21d085-84cb-5ebd-bfe7-b049dd0235bf
# ╟─5cd8587c-ac8e-5e47-a467-fcf9e3ff6cbf
# ╠═0a5fa45b-62ab-5b48-ba0d-9080acda76b4
# ╟─4b95e9d4-5782-5c4b-825c-40e70855be55
# ╟─0b9dfe4b-077d-5b34-b297-be4934312cee
# ╠═4863caf8-6dc8-5bd5-855d-d5ca0c834d56
# ╠═04cd12db-51c6-5668-b096-32ae45104626
# ╠═74d7063f-575c-59cb-a1ce-617e5268dfa5
# ╠═a0fa514e-ad06-5a95-8dbd-b899c898be68
# ╟─9e05289c-2dd7-54da-9930-73827e55eea5
# ╟─6df8035b-3add-54a3-8f65-dccadaea2fdf
# ╠═ee0b2146-2e5f-5877-8850-9f95dd89b7ff
# ╠═37ad75c8-1a70-56f1-9dbe-fdaf38f985e0
# ╟─a353be7f-d98d-561c-8a27-879526262322
# ╠═78b932ac-bb0a-53c8-b720-52d108e1a3c4
# ╟─bb04bc18-8b24-57ff-b49f-dd6b76ea2b7e
# ╟─4da52d6c-17a4-5733-9e82-42b39a14e550
# ╟─6fda2c95-288f-50b3-a533-c04bfcbbf0ca
# ╠═f23fc266-7222-5fae-bfab-07cb6ec44b64
# ╠═214de6b0-cb46-59a7-81c5-a82c36b98831
# ╠═99ea6fc9-5ac3-5181-9aa7-3660e3ea35da
# ╠═13a47e02-bd48-50a3-a511-af496bf82d49
# ╠═5bfb0dea-1609-5741-8beb-659d2738c2a1
# ╟─d74b1e91-0857-5553-ba47-e22794aa3342
# ╠═e4530f05-f119-51b1-9ef1-b33439eb4e2b
# ╟─0b9c81a3-3046-5001-9ec7-fc8c313c57e4
# ╟─62c92c2e-ce1b-5055-b098-f730c12fed08
# ╠═15c0dbc4-f7c7-5f2b-9609-beaaf4877d8d
# ╠═e4fcbe1b-d2a8-5f17-b317-a0254549d94b
# ╠═6e676655-81bf-5c47-a0d3-08b3b19b2756
# ╠═cc2ebe03-4d05-5530-b4c4-8ab69446a867
# ╟─7cd277eb-5bb0-5122-a579-83da030ad4cf
# ╠═7be55466-7b85-54d5-ab1e-5601ba360e95
