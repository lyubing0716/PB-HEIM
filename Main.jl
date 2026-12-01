include("SolvingSubroutines.jl")

function main(args)
    isempty(args) || error("Usage: julia --project=. Main.jl")
    neighbors = 4
    time_step_factor = 0.4
    grid = generate_grid(Quadrilateral, (10, 100), Vec((0.0, 0.0)), Vec((3.2, 32.4)))
    addcellset!(grid, "bar", x -> norm(x[2]) <= 32.4)
    addnodeset!(grid, "bottom", x -> abs(x[2]) < 1e-5)
    addnodeset!(grid, "left", x -> x[1] ≈ 0.0)
    addnodeset!(grid, "global_boundary_nodes", x -> abs(x[2]) < 1e-5 || abs(x[1]) < 1e-5)

    interpolation = Lagrange{RefQuadrilateral,1}()^2
    quadrature = QuadratureRule{RefQuadrilateral}(2)
    cellvalues = CellValues(quadrature, interpolation)
    dofs, constraints = create_boundary_conditions(grid, interpolation)
    # Stress in MPa, density in tonne/mm^3, and initial velocity in mm/s.
    mat = material_from_engineering_constants(71.1e3, 400.0, 0.33, 70.7, 2.7e-9)
    println("N = $neighbors, time step factor = $time_step_factor")
    steps, time = run_impact(grid, interpolation, cellvalues, dofs, constraints, mat, 370e3,
        2e-5, neighbors, time_step_factor)
    println("Completed $steps steps at t = $time s.")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
