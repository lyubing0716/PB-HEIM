struct Material
    G::Float64
    Ep::Float64
    K::Float64
    σy::Float64
    ρ::Float64
end

function material_from_engineering_constants(E, Ep, ν, σy, ρ)
    G = E / 2(1 + ν)
    K = E / 3(1 - 2ν)
    return Material(G, Ep, K, σy, ρ)
end

# The source case fixes damage at zero and includes this residual stiffness.
const UNDAMAGED_STIFFNESS = 1.0 + 1e-8

struct LocalProblem
    cells::Set{Quadrilateral}
    cells_idex::Vector{Int}
    boundary_nodes::Vector{Int}
    cell_map::OrderedDict{Int,Int}
    node_map::OrderedDict{Int,Int}
    inverse_node_map::Dict{Int,Int}
end

mutable struct VariablesAtGaussPoints{T<:Tensor{2,3}}
    F::T
    s₀::T
    s₀_record::T
    L::T
    s0_trial_norm::Float64
end

function VariablesAtGaussPoints()
    zero_tensor = zero(Tensor{2,3})
    return VariablesAtGaussPoints(diagm(Tensor{2,3}, 1.0), zero_tensor, zero_tensor, zero_tensor, 0.0)
end

struct J2Plasticity
    σy::Float64
    γ::Float64
end

J2Plasticity(mat::Material) = J2Plasticity(mat.σy, 0.0)

function create_dh(grid, interpolation)
    return map((:u, :v, :a)) do field
        dh = DofHandler(grid)
        add!(dh, field, interpolation)
        close!(dh)
        dh
    end
end

function create_boundary_conditions(grid, interpolation)
    dofs = create_dh(grid, interpolation)
    constraints = map((:u, :v, :a), dofs) do field, dh
        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(field, getnodeset(grid, "left"), (x, t) -> 0, 1))
        add!(ch, Dirichlet(field, getnodeset(grid, "bottom"), (x, t) -> 0, 2))
        close!(ch)
        ch
    end
    Ferrite.update!(constraints[1], 0.0)
    return dofs, constraints
end

function create_local_constraints(grid, global_dofs, local_dofs, fields, problem)
    left = getnodeset(grid, "left")
    bottom = getnodeset(grid, "bottom")
    return map((:u, :v, :a), global_dofs, local_dofs, fields) do field, global_dh, local_dh, values
        ch = ConstraintHandler(local_dh)
        nodal = nothing
        for (local_node, global_node) in problem.node_map
            global_node ∈ problem.boundary_nodes || continue
            nodes = Set([local_node])
            if global_node ∈ left
                add!(ch, Dirichlet(field, nodes, (x, t) -> 0, 1))
            end
            if global_node ∈ bottom
                add!(ch, Dirichlet(field, nodes, (x, t) -> 0, 2))
            end
            if global_node ∉ left && global_node ∉ bottom
                if nodal === nothing
                    nodal = Ferrite.evaluate_at_grid_nodes(global_dh, values, field)
                end
                prescribed = nodal[global_node]
                add!(ch, Dirichlet(field, nodes, (x, t) -> prescribed, [1, 2]))
            end
        end
        close!(ch)
        ch
    end
end
