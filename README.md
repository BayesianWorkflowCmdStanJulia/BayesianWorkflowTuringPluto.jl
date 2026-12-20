# BayesianWorkflowTuringPluto.jl

[![Notebooks](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowTuringPluto.jl/actions/workflows/Notebooks.yml/badge.svg)](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowTuringPluto.jl/actions/workflows/Notebooks.yml)

> **Status:** in progress. Chapters 1 to 5 are translated, the other chapters are not there yet. [docs/Todo.md](docs/Todo.md) lists the translation status of each notebook.

## Purpose

This project works through the examples of *Bayesian Workflow* by Andrew Gelman, Aki Vehtari and coauthors ([book repository](https://github.com/avehtari/Bayesian-Workflow)) in Pluto notebooks, with the models written as [Turing.jl](https://github.com/TuringLang/Turing.jl) `@model` functions.

The models are translations of the Stan models in [BayesianWorkflowCmdStanPluto](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPluto.jl), the reference project. Each translated notebook shows the Stan model, its Turing version and, at the end, both posteriors side by side, with the Stan model run through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl) v7. How Stan constructs map to Turing is described in [docs/Translation.md](docs/Translation.md).

Support functions, the Turing helpers (`turing_sample`, `posterior_df`, `turing_quap`, `pointwise_loglik`, …), the convergence diagnostics, PSIS-LOO and SBC helpers and the Bayesian Workflow datasets come from BayesianWorkflowTuringPlutoSupport.jl (not yet registered). Plots use (Cairo)Makie.jl.

The project follows RegressionAndOtherStoriesTuringPluto and [StatisticalRethinkingTuringPluto](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingTuringPluto.jl), which do the same for *Regression and Other Stories* and *Statistical Rethinking*.

The overview of all Bayesian Workflow projects is in [BayesianWorkflow.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflow.jl).

## Usage

The notebooks need:

* Julia 1.11 or later.
* Only for the Stan comparison cells: CmdStan.jl and a CmdStan installation (≥ 2.40). CmdStan.jl is not part of this project; add it to your default environment (`julia -e 'using Pkg; Pkg.add("CmdStan")'`), from where the notebooks load it. Point CmdStan.jl to the CmdStan installation with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`), e.g. in `~/.julia/config/startup.jl`; see the CmdStan.jl README. The comparison runs only when the environment variable `BWP_STAN` is `true`; without it the notebooks need neither CmdStan.jl nor CmdStan.

1. Clone this project and its support package into `~/.julia/dev`, next to each other, and install the dependencies. `Project.toml` finds the support package through `[sources]` (until it is registered), so use these folder names; BayesianWorkflow.jl comes from the registry:

```
$ cd ~/.julia/dev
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

* `notebooks/BW/00-Getting started.jl`: the linear regression of `00-A first pass through the workflow` (simulated data, prior and posterior predictive checks, PSIS-LOO), translated to Turing.jl and compared with Stan. It shows the pattern of the chapter notebooks.
* Chapters 1 to 5 (nine notebooks), with the same file names as the BayesianWorkflowCmdStanPluto notebooks.

The other chapters will follow; see [docs/Todo.md](docs/Todo.md).

## Testing

`test/runtests.jl` runs the notebooks and checks that every cell runs. How to use it, with examples of the `BWP_...` variables that select notebooks and control the run, is described in [Testing the notebooks](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflow.jl/dev/testing/) in the BayesianWorkflow.jl documentation.

## License

The code in this project is released under the [MIT License](LICENSE.md). The datasets come with BayesianWorkflow.jl and remain under the terms of their original sources.

## Acknowledgements

Of course, without the book *Bayesian Workflow* by Andrew Gelman, Aki Vehtari and coauthors, and their examples and data in the book repository, this project would not have been possible.
