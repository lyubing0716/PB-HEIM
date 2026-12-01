using Ferrite, Tensors, LinearAlgebra, SparseArrays
using DataStructures: DefaultDict, OrderedDict

include("ProblemDefinition.jl")
include("Explicit.jl")
include("Implicit.jl")
include("CriticalTimeStep.jl")
include("LocalRegions.jl")

function calculate_reference_radii(dh, cellvalues)
    radii = zeros(getnquadpoints(cellvalues), getncells(dh.grid))
    for (e, cell) in enumerate(CellIterator(dh))
        reinit!(cellvalues, cell)
        coords = getcoordinates(cell)
        for q in axes(radii, 1)
            radii[q, e] = spatial_coordinate(cellvalues, q, coords)[1]
        end
    end
    return radii
end

function apply_boundary_conditions(u, constraints, time)
    ch_u, ch_v, ch_a = constraints
    u_next, v_next, a_next = zero(u), zero(u), zero(u)
    Ferrite.update!(ch_u, time)
    apply!(u_next, ch_u)
    apply!(v_next, ch_v)
    apply!(a_next, ch_a)
    return u_next, v_next, a_next
end

function predict_explicit_step(u, v, a, constraints, time, dt)
    u_next, v_next, a_next = apply_boundary_conditions(u, constraints, time)
    free = Ferrite.free_dofs(constraints[2])
    v_half = v + 0.5 * dt .* a
    u_next[free] = u[free] + dt .* v_half[free]
    return u_next, v_next, a_next, v_half
end

function solve_local_step!(step, time, dt, mat, grid, cellvalues, dofs, previous_fields,
        next_fields, problem, cache, gp, plastic, radii)
    local_dofs = (cache.dh_u, cache.dh_v, cache.dh_a)
    u, v, a = local_region_value(local_dofs..., previous_fields..., cache.dof_map)
    constraints = create_local_constraints(grid, dofs, local_dofs, next_fields, problem)
    u_next, v_next, a_next = apply_boundary_conditions(u, constraints, time)
    predictor = u + v * dt + 1/4 * a * dt^2
    M = doassemble_M_u(cache.M, cellvalues, mat, cache.dh_u)
    solve_newton!(u_next, u, predictor, step, cache.subgrid,
        constraints[1], M, cache.K, cellvalues, cache.dh_u, dt, mat, gp, plastic, radii)

    free = Ferrite.free_dofs(constraints[2])
    v_next[free] = 2 * (u_next[free] - u[free]) / dt - v[free]
    a_next[free] = 2 * (v_next[free] - v[free]) / dt - a[free]
    return u_next, v_next, a_next
end

function run_impact(grid, interpolation, cellvalues, dofs, constraints, mat, initial_velocity,
        end_time, neighbors, time_step_factor)
    dh_u, dh_v, dh_a = dofs
    ch_u, ch_v, ch_a = constraints
    u, v, a = zeros(ndofs(dh_u)), zeros(ndofs(dh_v)), zeros(ndofs(dh_a))
    apply_analytical!(v, dh_v, :v, x -> [0.0, -initial_velocity], getcellset(grid, "bar"))
    apply!(u, ch_u)
    apply!(v, ch_v)
    apply!(a, ch_a)

    radii = calculate_reference_radii(dh_u, cellvalues)
    gp = [VariablesAtGaussPoints() for _ in axes(radii, 1), _ in axes(radii, 2)]
    plastic = fill(J2Plasticity(mat), size(radii))
    M = doassemble_M_u(allocate_matrix(dh_u), cellvalues, mat, dh_u)
    free = Ferrite.free_dofs(ch_v)
    M_free = M[free, free]
    node_to_cells = build_node_to_cells(grid)
    region_problems = LocalProblem[]
    caches = LocalSolverCache[]

    return advance_impact!(grid, interpolation, cellvalues, dofs, constraints, mat,
        end_time, neighbors, time_step_factor, u, v, a, free, M_free, gp, plastic,
        radii, node_to_cells, region_problems, caches)
end

function advance_impact!(grid, interpolation,
        cellvalues, dofs, constraints, mat, end_time, neighbors, time_step_factor,
        u, v, a, free, M_free, gp, plastic, radii, node_to_cells, problems, caches)
    dh_u = dofs[1]
    time = dt_previous = 0.0
    flip_cells = Int[]
    implicit_cells = Int[]

    for step in 1:999_999
        dt = isempty(problems) ? 1.5e-8 :
            time_step_factor * CriticalTimeStep_u(gp, plastic, cellvalues, dh_u, mat, grid,
                implicit_cells, dt_previous)

        release = Int[]
        if !isempty(problems) && mod(step, 100) == 0
            predicted, _, _, _ = predict_explicit_step(u, v, a, constraints, time + dt, dt)
            delta = predicted - u
            cell = Ferrite.CellCache(dh_u)
            delta_cell = similar(delta, length(celldofs(cell)))
            release = findall(problem -> local_region_can_be_released(
                problem, delta, cellvalues, gp, radii, cell, delta_cell), problems)

            if !isempty(release)
                remaining_cells = Set(e for i in eachindex(problems) if i ∉ release for e in problems[i].cells_idex)
                limit = CriticalTimeStep_u(gp, plastic, cellvalues, dh_u, mat, grid,
                    remaining_cells, dt_previous)
                dt_release = min(dt, 0.4 * limit)
                if isfinite(dt_release) && dt_release > 0
                    predicted, _, _, _ = predict_explicit_step(u, v, a, constraints,
                        time + dt_release, dt_release)
                    delta = predicted - u
                    filter!(i -> local_region_can_be_released(problems[i], delta, cellvalues,
                        gp, radii, cell, delta_cell), release)
                    if !isempty(release)
                        dt = dt_release
                    end
                else
                    empty!(release)
                end
            end
        end

        next_time = time + dt
        next_time > end_time && return step - 1, time
        isfinite(dt) && dt > 0 || error("Invalid time step $dt at step $step")
        time = next_time
        deleteat!(problems, release)
        deleteat!(caches, release)

        next_u, next_v, next_a, v_half = predict_explicit_step(u, v, a, constraints, time, dt)
        detect_flip_candidates!(flip_cells, next_u - u, cellvalues, dh_u, gp, radii)
        candidates = getcells(grid, flip_cells)
        region_cells = Set(cell for p in problems for cell in p.cells)
        if !isempty(candidates) && !(Set(candidates) ⊆ region_cells)
            problems = rebuild_local_problems(grid, flip_cells, neighbors, node_to_cells, problems)
            caches = [create_local_solver_cache(create_subgrid(grid, problem),
                interpolation, dh_u, problem) for problem in problems]
        end
        implicit_cells = unique([e for p in problems for e in p.cells_idex])

        # Each implicit region starts from the state before the global explicit update.
        local_states = map(problems, caches) do problem, cache
            refresh_subgrid!(cache.subgrid, grid, problem)
            cells = problem.cells_idex
            (; gp=deepcopy(gp[:, cells]), plastic=plastic[:, cells], radii=radii[:, cells])
        end

        UpdateGrid_and_VariablesGps!(u, next_u, v_half, grid, cellvalues, dh_u, gp, radii)
        force = doassemble_Fᵤ(cellvalues, dh_u, mat, plastic, gp, dt)
        next_a[free] = M_free \ force[free]
        next_v[free] = v_half[free] + 0.5 * dt .* next_a[free]

        for (problem, cache, local_state) in zip(problems, caches, local_states)
            next_fields = (next_u, next_v, next_a)
            local_fields = solve_local_step!(step, time, dt, mat, grid,
                cellvalues, dofs, (u, v, a), next_fields, problem, cache, local_state.gp,
                local_state.plastic, local_state.radii)
            all(p -> det(p.F) > 0, local_state.gp) || error("Invalid implicit mesh at step $step")
            Mapping_grid!(grid, cache.subgrid, problem)
            Mapping_variables(next_fields..., local_fields..., local_state.gp, gp,
                local_state.plastic, plastic, cache.dof_map, problem)
        end

        u, v, a = next_u, next_v, next_a
        dt_previous = dt
    end

    error("Reached the time-step limit before the end time")
end

function local_region_can_be_released(problem, delta, cellvalues, gp, radii, cell, delta_cell)
    for e in problem.cells_idex
        reinit!(cell, e)
        reinit!(cellvalues, cell)
        copyto!(delta_cell, view(delta, celldofs(cell)))
        coords = getcoordinates(cell)
        for q in axes(gp, 1)
            F = gp[q, e].F
            J = det(F)
            F_plane = Tensor{2,2}((F[1,1], F[2,1], F[1,2], F[2,2]))
            gradient = function_gradient(cellvalues, q, delta_cell)
            r = spatial_coordinate(cellvalues, q, coords)[1]
            J_pred = det((one(gradient) + gradient) ⋅ F_plane) * (r / radii[q, e])
            isfinite(J_pred) && J_pred > 0.99 && abs(J_pred - J) / J < 0.01 || return false
        end
    end
    return true
end
