# PB-HEIM
A penalty-based hybrid explicit-implicit method for suppressing mesh inversion.

Axisymmetric impact of an aluminum 1100 cylinder with four neighbor expansions (`N = 4`).

From the extracted directory, run with Julia 1.10.2.

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. Main.jl
```

The reference run on Windows completed 2,380 steps and reached approximately 19.9984 μs. The solver reports completion in the terminal.
