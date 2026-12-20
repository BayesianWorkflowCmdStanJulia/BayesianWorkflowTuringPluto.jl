# Todo: translation status

The models of the BayesianWorkflowCmdStanPluto notebooks (`notebooks/BW`, 110 notebooks) are being translated to Turing.jl one notebook at a time. Every translated notebook ends with the Stan version of its models and a `compare_with_stan` table; a translation counts as done when the posterior means agree with Stan's within about 0.1 posterior sd (|z| < 0.1).

So far chapters 1 to 31 are translated (the status table below); `00-A first pass through the workflow` is translated as `00-Getting started`.

| CmdStan notebook | Status |
|:--|:--|
| 00-A first pass through the workflow | [x] translated as `00-Getting started` (`linreg`), compared with Stan, largest \|z\| 0.02 |
| 01-Bayesian theory and Bayesian practice | [x] 2 models, compared with Stan (largest \|z\| 0.06: sigma of the flat-prior model, whose posterior has infinite variance); least-squares line 49.4 + 1.5x as the book; b 0.03 (sd 0.20), book 0.02 (0.20) |
| 02-Statistical modeling and workflow | [x] 4 models (5 fits), compared with Stan (largest \|z\| 0.04); simulated data only (the chapter has no code or numbers); scenario 4 sigma 0.69 ≈ √0.5, as described |
| 03-Computational tools | [x] 4 models, compared with Stan (largest \|z\| 0.05); bioassay a 0.59 (0.77), b 6.35 (2.49), book 0.64 (0.76), 6.50 (2.52) |
| 04-Introduction to workflow | [x] 8 models (14 fits compared), compared with Stan (largest \|z\| 4.2, 1.2 and 0.55 on simulated exams, where the IRT posterior has two modes and the chains of both samplers do not always end up in the same one; 0.27 for the deliberately broken model, 0.21 for one more simulated exam, 0.13 for the bivariate model, below 0.1 for the others, with the real data); multilevel means 0.85/1.66/1.08/0.26, book 0.84/1.66/1.09/0.25; IRT medians -0.84/0.83/1.56, sigma_gamma 0.23, book -0.82/0.82/1.56, about 0.3 |
| 05.01-Initial models and assumptions | [x] 6 models (7 fits), compared with Stan (largest \|z\| 0.05); 8 schools mu 95% (-2.1, 18.0), book about (0, 16), from the uniform prior on tau, as with CmdStan |
| 05.06-Prior distribution | [x] 4 models (7 fits), compared with Stan (largest \|z\| 0.04); y = 3: theta 0.030 (sd 0.017), 90% (0.008, 0.062), book 0.03 (0.017), (0.008, 0.061); y = 0: phi 90% (-193, -14), book (-193, -72) |
| 05.09-Prior predictive checking | [x] no models, ported (prior simulation only) |
| 05.10-Tail behavior | [x] 3 models (6 fits), compared with Stan (largest \|z\| 0.03); Cauchy prior theta 1.28 and 9.78, book 1.3 and 9.8; bias model (ybar = 10) theta 0.20, bias 9.58, book 0.2 and 9.6 |
| 05.11-Exercises | [x] 4 models (7 fits), compared with Stan (largest \|z\| 0.09); beta blockers odds ratio 0.559, 95% (0.33, 0.90); rounding model sigma 0.060, against 0.070 treated as exact (true 0.04) |
| 06.01-Simulation to express inference | [x] 3 models, compared with Stan (largest \|z\| 0.04); 80% intervals a (45.7, 51.5), b (1.73, 2.78), a/b (16.6, 29.5), book (47.6, 52.3), (1.5, 2.3), (20.6, 34.8) (the simulated data differ) |
| 06.02-Point estimates and uncertainties | [x] 4 models, compared with Stan (largest \|z\| 0.05); bioassay slope central 90% (2.74, 10.84), shortest (2.11, 10.01); the shortest interval of tau reaches 0 (the book gives no numbers) |
| 06.03-Measurement error experiment | [x] no Stan models (least squares), ported; the slope is attenuated from 0.3 to about 0.1, as in Figure 6.3 |
| 06.04-Simulating a process and inference | [x] 4 fits of one model (4 scenarios), compared with Stan (largest \|z\| 0.05); regression estimates 10.9 ± 0.6, 11.3 ± 0.8, 10.9 ± 0.8, 9.7 ± 1.0, book 9.7 ± 0.6, 9.7 ± 0.8, 10.5 ± 0.8, 7.3 ± 0.9 (the simulated data differ) |
| 06.05-Exercises | [x] 4 models, compared with Stan (largest \|z\| 0.09); `mixed_obs` and the log-scale Latin square compared with 5000 draws per chain |
| 07.01-Poststratification | [x] 1 model, compared with Stan (largest \|z\| 0.12 for one age effect, Monte Carlo error) |
| 07.02-Causal inference as generalization | [x] 5 models (8 fits), compared with Stan (largest \|z\| 0.06); SATE/PATE -1.09/-0.71, -1.17/-0.76, -0.43/-0.30 |
| 07.03-From inference to decision | [x] compared with Stan (largest \|z\| 0.01); probabilities 0.065, 0.804, 0.131, book 0.07, 0.80, 0.13 |
| 07.05-Exercises | [x] 2 models with 88 and 151 quantities, compared with Stan (largest \|z\| 0.08); sampled with reverse-mode automatic differentiation; average predictive comparison of the incentive 0.058 |
| 08.01-Displaying high-dimensional inference | [x] no models, ported (forecast simulations only) |
| 08.02-Posterior predictive checking | [x] 4 models (5 fits), compared with Stan (largest \|z\| 0.05); Figure 8.5 on simulated data |
| 08.03-Cross validation checking | [x] 1 model (2 fits), compared with Stan (largest \|z\| 0.09; `mu` of the binomial model has a bulk ESS of about 200 in both samplers); simulated data |
| 08.04-Influence of individual data points | [x] 2 models (3 fits), compared with Stan (largest \|z\| 0.05) |
| 08.05-Influence of likelihood and prior information | [x] 2 models (3 fits), compared with Stan (largest \|z\| 0.04); sleep study slope 11.33 (weak prior) against 2.29 (narrow prior), the prior-data conflict of Figure 8.11 |
| 08.06-Exercises | [x] 7 models (8 fits), compared with Stan (largest \|z\| 0.05); a prior worth 56 NBA games (33, 86); three fits use 4000 draws per chain |
| 09.03-Visualizing models in relation to each other | [x] 4 models (12 fits), compared with Stan (largest \|z\| 0.09); PATE -0.02, -0.28, -0.29, -0.30 for models 1-4, as in Figure 9.1 |
| 09.04-Model selection using predictive performance | [x] 14 models (plus the exact LOO refits), compared with Stan (largest \|z\| 0.10); milk M4 vs M1 3.9 ± 2.5 (book 4.2 ± 2.4), sleep M3 vs M3t -41.2 ± 13.6 (book -41.7 ± 13.4), roaches M2 vs M3 -22.6 ± 6.7 (book -23.0 ± 6.9) |
| 09.06-Stacking and predictive model averaging | [x] 4 models, compared with Stan (largest \|z\| 0.06); stacking weight of milk M4 1.00 |
| 09.07-Model expansion | [x] 4 models, compared with Stan (largest \|z\| 0.07); M3t nu median 2.5 (90% 1.7, 4.1) |
| 09.08-Exercises | [x] 6 models, compared with Stan (largest \|z\| 0.04); the ODEs solved in closed form |
| 10.01-Degenerate analyses | [x] no Stan models, ported (the simulations are not in the book) |
| 10.05-Simulated-data experimentation | [x] 2 models, compared with Stan (largest \|z\| 0.06); hot hand 46/54, 57/43, 49/51 % as the book; least squares y = 49.4 + 1.5x |
| 10.06-Exercises | [x] no Stan models, ported (no answers in the book) |
| 11.01-The typical set | [x] no models, ported; entropy 141.9 and typical set (-162.0, -125.6), as the book |
| 11.04-How many chains and iterations | [x] 2 models, compared with Stan (largest \|z\| 0.14 for tau of the centered 8 schools model, 218 divergent transitions, R-hat 1.06; non-centered 0.04) |
| 11.06-How many digits to report | [x] 1 model, compared with Stan (largest \|z\| 0.04); slope 1.94 (0.63, 3.22) per century, book 1.97 (0.673, 3.24); P(slope > 0) 0.9945, book 0.993 |
| 11.08-Exercises | [x] 5 models, compared with Stan (largest \|z\| 0.09); exponential decay c 10.0 ± 6.8 (b = 0.2) and 21.0 ± 4.7 (c = 20), text 10 ± 6 and 21 ± 5; the Cauchy tails are underexplored when sampled directly (q99 20.4, exact 31.8) |
| 11.09-Exercises, Gaussian process and HMC | [x] 1 model (2 fits), compared with Stan (largest \|z\| 0.13: rho, strongly autocorrelated, Monte Carlo error; single-year ages 0.07); hand-written gradient of the GP log likelihood as a ReverseDiff rule; a Laplace approximation replaces Pathfinder and fails (rho 0.12, MCMC 2.3); about 10 minutes |
| 12.02-Discovering computational challenges | [x] all models of the section, compared with Stan (largest \|z\| 0.04) |
| 12.03-Failure modes and steps forward | [x] all models, compared with Stan; below 0.1 except the cases the chapter is about: the separated logistic regression and the Cauchy priors (heavy tails, \|z\| up to 0.73), the bimodal t4 model and the Poisson regression with bad starting values (chains stuck, on both sides), and the centered hierarchical model (\|z\| 0.21, a funnel) |
| 12.04-Using modeling ideas to address computing problems | [x] all models, compared with Stan; below 0.1 except the sum of exponentials with flat priors (fails in both), with normal(0, 1) priors (\|z\| 0.15) and Lotka-Volterra with 6 data points (\|z\| 0.27, a funnel) |
| 12.06-Exercises | [x] all models, compared with Stan; the latent-variable model does not converge for a measurement error of 5 or more in either sampler, all marginalized models agree (largest \|z\| 0.10); the latent fits (1003 parameters) take most of the run time |
| 12.07-Exercises, declining exponentials and treatment error models | [x] all models (30 fits), compared with Stan; below 0.1 except fits that fail or hardly mix: free b2 0.2 and 0.5 (Turing's runs fail, Stan's do not), prior scales 1, 2 and 100 (\|z\| 0.11 to 0.42) |
| 13.01-Approximations based on posterior modes | [x] 2 models (the centered 8 schools model only optimized), compared with Stan (largest \|z\| 0.06); Laplace (`turing_quap`) Pareto k 0.58 (CmdStan about 0.7); PSIS corrects the beta mean from 6.51 to 8.82 (NUTS 8.85) |
| 13.02-Variational inference and Pathfinder | [x] 3 models, compared with Stan (largest \|z\| 0.03); ADVI is Turing's `vi`: sd of beta mean-field 2.7, full-rank 3.1, NUTS 3.9; Pathfinder mean 6.4 (CmdStan 6.43) |
| 13.03-Simulation-based inference | [x] 1 model, compared with Stan (largest \|z\| 0.04); ABC table as with CmdStan |
| 13.04-Divide-and-conquer algorithms | [x] 1 model (10 fits), compared with Stan (largest \|z\| 0.03) |
| 13.05-Fitting simpler models | [x] 1 model in 4 variants, compared with Stan (largest \|z\| 0.70: sigma0 of the centered full model, a funnel that neither sampler samples reliably; a non-centered reference is added; the other variants up to 0.14) |
| 13.08-Exercises | [x] 5 models, compared with Stan (largest \|z\| 0.11: tau of the centered one-group model, a funnel; the others below 0.07); CD4 slope -2.95 (0.50) per year; Laplace + PSIS k 0.68 |
| 13.09-Exercises, MRP and variational inference | [x] 2 models (3 comparisons), compared with Stan (largest \|z\| 0.11: a state-level scale of the MRP model; the others below 0.08); MRP RMSE 0.039 against 0.066 for raw means; ADVI variance over conditional variance 0.98-1.03 (CmdStan 1.03-1.22) |
| 14.01-The process of simulation-based calibration checking | [x] 1 model, compared with Stan (largest \|z\| 0.03); 500 SBC fits with `turing_sbc_run` pass (gamma mu 0.005, sigma 0.061, threshold 0.0027) |
| 14.02-Visual and numerical calibration diagnostics | [x] no models, ported (simulated rank scenarios only) |
| 14.03-Incorporating calibration checking into workflow | [x] 3 models, compared with Stan (largest \|z\| 0.12: the separated logistic regression with normal(0, 100) priors, long tails; the others below 0.06); wide priors: divergences in 81% and 76% of fits (CmdStan 81% and 77%), both pass; the sigma-as-variance bug fails on sigma; posterior SBC: NUTS passes, mean-field ADVI fails for a and b, as with CmdStan |
| 14.05-Exercises | [x] 2 models, compared with Stan (largest \|z\| 0.02); recip regression divergent in 11/55/90% of fits for N = 100/10/1 (CmdStan 9/54/89%), sigma fails at N = 1, as with CmdStan; bioassay passes, 11% divergent (CmdStan 13%) |
| 14.06-Exercises, SBC for the bioassay model | [x] 1 model, compared with Stan (largest \|z\| 0.09); sigma0 = 100: b fails; sigma0 = 5: a fails, as with CmdStan; all 9 designs pass (with CmdStan J = 10, n = 1 fails) |
| 14.07-Exercises, SBC for the exam model | [x] 1 model (84 parameters), compared with Stan (largest \|z\| 0.10); all 14 SBC checks pass (CmdStan: mu_beta failed with the tighter hyperpriors); divergences 44% and 28% (CmdStan 49% and 36%); hand-written gradient; about 13 minutes |
| 15.01-Writing code for single or multiple uses | [x] 3 models, compared with Stan (largest \|z\| 0.04); the book has no code or numbers |
| 15.02-Version control | [x] 2 models, compared with Stan (largest \|z\| 0.03); the git demo versions the Julia model source in a temporary repository |
| 15.03-Testing as you go | [x] no models; ported with the Turing support package |
| 15.04-Making it essentially reproducible | [x] 1 model, compared with Stan (largest \|z\| 0.03); the same seed gives identical draws; records Julia and Turing package versions |
| 15.05-Making it readable and maintainable | [x] 4 models, compared with Stan (largest \|z\| 0.05); shared Julia functions replace the Stan functions block |
| 15.06-Exercises | [x] 5 models, compared with Stan (largest \|z\| 0.04); pedantic-mode warnings only in the comparison section |
| 16.01-Model for two movies | [x] 2 models, compared with Stan (largest \|z\| 0.07) |
| 16.02-Extending the model to J movies | [x] 1 model, compared with Stan (largest \|z\| 0.04) |
| 16.03-Item-response model for raters and movies | [x] 2 models, compared with Stan (largest \|z\| 0.06); balanced mu 2.91, sigma_a 0.57, sigma_b 0.48, sigma_y 2.02 (book 3.19, 0.54, 0.52, 2.03); unbalanced sigma_a 0.71, sigma_b 0.34 (book 0.55, 0.61); Stan agrees on the same simulated data |
| 17.01-Priors for linear models | [x] 4 models, compared with Stan (largest \|z\| 0.05); b0 268.2, slope 11.34, sigma 51.1; book 268.17, 11.34, 51.21; narrow-prior slopes 2.31 and 8.09 against the book's 3.8 and 9.2 (the book used the unfiltered data; Stan agrees with Turing) |
| 17.02-Priors for linear multilevel models | [x] 2 models, compared with Stan (largest \|z\| 0.08); fit4 sd 32.0 / 7.1, cor 0.22, slope 11.23, sigma 25.9; book 31.72 / 7.25, 0.21, 11.26, 25.93 |
| 17.03-Priors for generalized linear multilevel models | [x] 4 models, compared with Stan (largest \|z\| 0.06); fit5 as the book; fit_ln2 differs from the book (unfiltered data), as with Stan |
| 17.04-Model checking | [x] 6 models (plus 9 LOO refits), compared with Stan (largest \|z\| 0.11: one varying intercept of the t model fit3t; the others up to 0.08); elpd_diff fit4 vs fit5 -12.3 (5.2), fit4 vs fit4t -40.1 (13.9), fit4t vs fit4lt -4.6 (2.2); book -10.6 (4.1), -38.7 (12.5), -3.7 (2.2) |
| 18.01-Initial models | [x] 3 models, compared with Stan (largest \|z\| 0.20: the binomial model, low ESS in both samplers; the others below 0.1) |
| 18.02-Model extension and sensitivity analysis | [x] 4 models, compared with Stan (largest \|z\| 0.20, the binomial model again); fit_normal against beta-binomial -538.5 (33.5), as the book |
| 18.03-Model refinement and treatment effect | [x] 2 models, compared with Stan (largest \|z\| below 0.1); fit_betabinomial2 -31.9 (10.3), book -34.3 (9.9); P(smaller expected use) 0.99, as the book |
| 18.04-Sensitivity to the data model and predictive performance | [x] 5 models, compared with Stan (largest \|z\| 0.10); fit_normal2b -270.9 (23.4), book -269.4 (23.6); 2b against 3b -0.9 (2.5), book -0.9 (2.3) |
| 19.01-A test with uncertain sensitivity and specificity | [x] 2 models, compared with Stan (largest \|z\| 0.02) |
| 19.02-Hierarchical model for varying testing conditions | [x] 2 models, compared with Stan (largest \|z\| 0.02); pi 0.016 (0.000, 0.091) and 0.013 (0.000, 0.021), book 0.016 (0.000, 0.160) and 0.013 (0.001, 0.021) |
| 19.03-Prior sensitivity analysis | [x] 55 fits, compared with Stan at tau = (0.5, 0.5) and (1, 1) (largest \|z\| 0.12: the mean of pi at (1, 1), an undetermined right tail; the median agrees); median of pi insensitive to tau, interval sensitive, as in the book |
| 19.04-Extensions of the model | [x] 1 model (MRP, 94 parameters), compared with Stan (largest \|z\| 0.08) |
| 20.01-Mixture model for a time series competition | [x] 1 model, compared with Stan (largest \|z\| 0.04); theta 0.54/0.24/0.22, sigma 0.40, as the book; odds 1 in 390,000 (normal approximation), book 1 in 240,000 |
| 21.01-A series of models | [x] 6 models, compared with Stan; LOO against bfit_0h -12.0/-4.1/-3.1; book -12.2/-4.4/-3.5 |
| 21.02-Further model checking | [x] 2 models, compared with Stan (largest \|z\| 0.07); leave-future-out bfit_0h against bfit_4 -2.0 (3.8), book -2.2 (3.4) |
| 21.03-Summarizing inferences and simulated-data experimentation | [x] 2 models on 6 datasets, compared with Stan (largest \|z\| 0.10, Monte Carlo error) |
| 22.01-Synthetic data and censoring | [x] 2 models (5 fits), compared with Stan (largest \|z\| 0.05) |
| 22.02-Censoring as missing data and discrete outcomes | [x] 4 models (7 fits), compared with Stan (largest \|z\| 0.07, imputed times included); the book gives no numbers |
| 23.01-Finding the bug | [x] 4 models, compared with Stan (largest \|z\| 0.09) |
| 23.02-Prior rankings and a discrete-data model | [x] 5 models, compared with Stan (largest \|z\| 0.07) |
| 23.03-Evaluating models based on predictive accuracy | [x] 11 models, compared with Stan (largest \|z\| 0.09) |
| 24.01-Poisson and negative binomial models | [x] 5 models, compared with Stan (largest \|z\| 0.08) |
| 24.02-Poisson model with varying intercepts | [x] 2 models, compared with Stan (largest \|z\| 0.08); varying intercepts with 4 x 4000 draws thinned by 4, as with CmdStan; conditional LOO -630.2 (book -625.3); K-fold NB -4.7 (7.8) and -1.5 (7.2) (book -0.7 and -0.6, CmdStan -4.8 and -1.7); integrated LOO -878.4, NB -3.5 (7.7) (book -878.4, -3.7 (7.6)) |
| 24.03-Zero-inflated negative binomial model | [x] 4 models, compared with Stan (largest \|z\| 0.06) |
| 25.01-Logistic regression and a model from first principles | [x] 2 models, compared with Stan (largest \|z\| 0.06); a 2.23, b -0.26, sigma 1.53 degrees (sd 0.02), as the book |
| 25.02-Model expansion for the new data | [x] 9 models, compared with Stan (largest \|z\| 0.10, golf_prop_2) |
| 26.01-A hidden Markov model for white shark movements | [x] 3 models, compared with Stan (largest \|z\| 0.09, chains in the main mode); all 10 ordered chains in the main mode (some of Stan's are stuck at mu1 ≈ mu2, as in the book); 6 of 10 non-exchangeable chains with mu1 > mu2 |
| 26.02-State decoding and model checking | [x] 1 model, compared with Stan (largest \|z\| 0.09); generated quantities computed in Julia, state-1 probability means within 0.012 of Stan's; chum decoded as state 1 in 99% of draws (CmdStan 99%) |
| 26.03-Covariates in the transition probabilities | [x] 2 models, compared with Stan (largest \|z\| 0.04); chum coefficients -0.62 and 2.34 (Stan -0.62 and 2.34; the book reports none) |
| 26.04-Varying intercepts by track | [x] 2 models, compared with Stan (largest \|z\| 0.07); 175 parameters, ReverseDiff with a trackwise gradient rule for the likelihood |
| 27.01-The data and additive decompositions | [x] 3 models, compared with Stan (largest \|z\| 0.06) |
| 27.02-Gaussian process models and the inference workflow | [x] 5 models, compared with Stan (largest \|z\| 0.19: short runs, 400 draws on both sides) |
| 27.03-Special days and priors for the day-of-year effects | [x] 6 models, compared with Stan (\|z\| large for horseshoe lambdas and for coefficients and hyperparameters of the unconverged short runs of both samplers; sigma and the floating-day effects agree); LOO 8 RHS ahead of 8t by 3.7 (7.2) (CmdStan 8t ahead by 12.5); nu 0.74 |
| 27.04-The final model | [x] 1 model, compared with Stan (largest \|z\| 0.58, a day-of-year effect; sigma_f4 and nu 0.2 and 0.3, small ESS in both samplers); 2 chains of 300 draws (CmdStan 4 of 1000); nu 0.71 (book about 0.6); Pr(negative) April 1st 0.89 and Halloween 0.83 (book 0.92 and 0.83) |
| 28.01-Priors for regression coefficients | [x] 3 models (5 fits), compared with Stan (largest \|z\| 0.68: a horseshoe local scale lambda with a Cauchy-like posterior tail; below 0.1 otherwise); flat prior R2 0.28, LOO-R2 0.14 (book 0.32, 0.19, as with CmdStan) |
| 28.02-Marginal posteriors and model checking | [x] 1 model, compared with Stan (largest \|z\| 0.08) |
| 28.03-Projection predictive variable selection | [x] 1 model (2 fits), compared with Stan (largest \|z\| 0.08); Portuguese R2 0.34, LOO-R2 0.31 (book 0.31, 0.27); suggested sizes math 6, Portuguese 7 (book 4 and 7, CmdStan 6 and 7) |
| 29.01-Fitting and understanding the model | [x] no Stan models: the lme4 glmer fits with MixedModels.jl, as in the CmdStan notebook; intercept and sds as in the book |
| 29.02-Non-centered parameterizations | [x] 2 models, compared with Stan (largest \|z\| 0.13: short 200+200 runs of a non-identified and a poorly mixing model, as the book diagnoses); model 1 a -2.40 (0.41), R-hat 1.05 (book -2.8 (0.43), 1.09); model 2 sigma_item 2.45, R-hat 1.05, ESS 78 (book 2.5, 1.14, 28) |
| 29.03-Centered parameterization and comparison to lme4 | [x] 2 models, compared with Stan (largest \|z\| 0.06 for the final run, 0.07 for the short run); sigma_item 2.42 (0.36), ESS 4823 (book 2.4 (0.33), ESS 1905); Figure 29.5 with MixedModels.jl: average 90% interval widths, respondents 2.64 (lme4 2.52), items 0.32 (lme4 0.34; book: Bayes slightly wider) |
| 30.01-The simplified model | [x] 1 model, compared with Stan (largest \|z\| 0.02); L-BFGS runs take the place of Pathfinder, the closed-form Kepler solution that of the ODE solver |
| 30.02-The full model | [x] 1 model, compared with Stan (largest \|z\| 0.06); 8 chains with a dense metric |
| 31.01-Developing the mixture submodel | [x] 3 models, compared with Stan (largest \|z\| 0.31 and 0.18: the book's first two programs, whose posteriors are multimodal; ordered 0.06); ordered SBC: 23 of 100 fits divergent (book about 1 in 4), the rest passes |
| 31.02-Developing the logistic regression submodel | [x] 3 models, compared with Stan (largest \|z\| 0.03) |
| 31.03-Putting it together | [x] 1 model, compared with Stan (largest \|z\| 0.05); 39 of 200 fits divergent, all with Fano factor < 1.8; with rejection 1 of 500 divergent; 95% coverage of beta[1] 0.926 (0.90-0.95; book 93-97%); beta[2] excludes 0 in 48% (book about 50%); beta[1] gamma 0.0007 (threshold 0.0025; CmdStan 0.0026 on the same datasets, same mean rank) |

Notebooks without Stan models (for example the discussion chapters 1 to 4) will be ported with their code unchanged.

## Support package

* `sbc_run` of BayesianWorkflowCmdStanPlutoSupport fits a Stan model to many simulated data sets with CmdStan and is not in BayesianWorkflowTuringPlutoSupport. The SBC notebooks (14.x, 31.x) need a Turing version of it (simulate, `turing_sample`, `sbc_rank` of thinned draws, `rhat`); the rank, γ and ECDF band functions (`sbc_rank`, `sbc_gamma`, `sbc_gamma_threshold`, `sbc_ecdf_band`, `sbc_plot`) are already there.
* The convergence diagnostics (`rhat`, `ess_bulk`, …) follow the R `posterior` package. MCMCChains.jl and MCMCDiagnosticTools.jl export a `rhat` too: a notebook that runs `using MCMCChains` itself must qualify it (`BayesianWorkflowTuringPlutoSupport.rhat`).
