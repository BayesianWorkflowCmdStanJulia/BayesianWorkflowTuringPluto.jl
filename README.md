# BayesianWorkflowTuringPluto.jl

[![CI](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowTuringPluto.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowTuringPluto.jl/actions/workflows/CI.yml)

> **Status:** new. The notebooks of the book are not there yet: so far the project has one getting-started notebook. [docs/Todo.md](docs/Todo.md) lists the translation status of each notebook.

## Purpose

This project will work through the examples of *Bayesian Workflow* by Andrew Gelman, Aki Vehtari and coauthors ([book repository](https://github.com/avehtari/Bayesian-Workflow)) in Pluto notebooks, with the models written as [Turing.jl](https://github.com/TuringLang/Turing.jl) `@model` functions.

The models are translations of the Stan models in [BayesianWorkflowCmdStanPluto](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPluto.jl), the reference project. Each translated notebook shows the Stan model, its Turing version and, at the end, both posteriors side by side, with the Stan model run through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl) v7. How Stan constructs map to Turing is described in [docs/Translation.md](docs/Translation.md).

Support functions, the Turing helpers (`turing_sample`, `posterior_df`, `turing_quap`, `pointwise_loglik`, …), the convergence diagnostics, PSIS-LOO and SBC helpers and the Bayesian Workflow datasets come from BayesianWorkflowTuringPlutoSupport.jl (not yet registered). Plots use (Cairo)Makie.jl.

The project follows RegressionAndOtherStoriesTuringPluto and [StatisticalRethinkingTuringPluto](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingTuringPluto.jl), which do the same for *Regression and Other Stories* and *Statistical Rethinking*.

The overview of all Bayesian Workflow projects is in [BayesianWorkflow.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflow.jl).

## Usage

The notebooks need:

* Julia 1.11 or later.
* Only for the Stan comparison cells: CmdStan.jl and a CmdStan installation (≥ 2.40). CmdStan.jl is not part of this project; add it to your default environment (`julia -e 'using Pkg; Pkg.add("CmdStan")'`), from where the notebooks load it. Point CmdStan.jl to the CmdStan installation with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`), e.g. in `~/.julia/config/startup.jl`; see the CmdStan.jl README. The comparison runs only when the environment variable `BWP_STAN` is `true`; without it the notebooks need neither CmdStan.jl nor CmdStan.

1. Clone this project, its support package and BayesianWorkflow.jl into `~/.julia/dev`, next to each other, and install the dependencies. `Project.toml` finds the support package, and the support package finds BayesianWorkflow.jl, through `[sources]` (until the packages are registered), so use these folder names:

```
$ cd ~/.julia/dev
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflow.jl.git BayesianWorkflow
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowTuringPlutoSupport.jl.git BayesianWorkflowTuringPlutoSupport
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowTuringPluto.jl.git BayesianWorkflowTuringPluto
$ cd BayesianWorkflowTuringPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

2. Start a Pluto notebook server from an environment that includes `Pluto`:

```
$ cd notebooks
$ julia

julia> using Pluto
julia> Pluto.run()
```

3. A Pluto page opens in your browser. Select a notebook in the `open a file` entry box, e.g. type `./BW/`.

## Using Pluto's package management (or not!)

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowTuringPluto"))`, so they run inside this project's environment instead of Pluto's built-in package manager. This requires the project to be cloned in `~/.julia/dev` as shown above. Switching between notebooks is also much faster this way.

## Notebooks

* `notebooks/BW/00-Getting started.jl`: the linear regression of `00-A first pass through the workflow` (simulated data, prior and posterior predictive checks, PSIS-LOO), translated to Turing.jl and compared with Stan. It shows the pattern the other notebooks will follow.

The other notebooks will follow the 110 BayesianWorkflowCmdStanPluto notebooks; see [docs/Todo.md](docs/Todo.md).

## Testing

`test/runtests.jl` runs every notebook, each in its own Julia process, and records one test per notebook:

```
$ julia --project=. test/runtests.jl
```

`BWP_NOTEBOOKS` (run only notebooks whose path contains this text), `BWP_NTASKS` (notebooks run at once, default 4), `BWP_TIMEOUT` (seconds per notebook, default 2400), `BWP_STAN` (`true`: also run the Stan comparisons, which needs CmdStan.jl in your default environment and a CmdStan installation) and `BWP_SLOW` (`true`: also run the slow notebooks listed in `test/slow_notebooks.txt`, which are otherwise skipped unless `BWP_NOTEBOOKS` is set) control the run. The test runs the cells in the order they are saved in the file, so a cell must come after the cells it uses.

On GitHub, CI (`.github/workflows/CI.yml`) runs the notebooks, with the Stan comparisons, on every push to `main` and on every pull request; the slow notebooks (those over about 12 minutes, listed in `test/slow_notebooks.txt`) are left out there. A weekly run (Sundays) and runs started by hand (Actions > CI > Run workflow) include them and get a 240-minute limit instead of 120. It checks out the `main` branches of the support package and BayesianWorkflow.jl next to this project and installs CmdStan.

`test/check_notebook.jl` runs one notebook and prints its comparison with Stan:

```
$ BWP_STAN=true julia --project=. test/check_notebook.jl "notebooks/BW/00-Getting started.jl"
```

The tests of the Turing helpers are in BayesianWorkflowTuringPlutoSupport.jl.

## Acknowledgements

Of course, without the book *Bayesian Workflow* by Andrew Gelman, Aki Vehtari and coauthors, and their examples and data in the book repository, this project would not have been possible.
