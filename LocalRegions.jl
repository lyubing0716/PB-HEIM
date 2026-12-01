function build_node_to_cells(grid)
    node_to_cells = DefaultDict{Int,Vector{Quadrilateral}}(() -> Quadrilateral[])
    for cell in getcells(grid)
        for node in cell.nodes
            push!(node_to_cells[node], cell)
        end
    end
    return node_to_cells
end

function find_boundary_nodes(grid::Grid, local_region, node_to_cells::DefaultDict)
    boundary_nodes = Set{Int}()
    global_bnodes = grid.nodesets["global_boundary_nodes"]
    for cell in local_region
        for node in cell.nodes
            is_global_boundary = node ∈ global_bnodes
            is_shared_outside = any(c ∉ local_region for c in node_to_cells[node])
            if is_global_boundary || is_shared_outside
                push!(boundary_nodes, node)
            end
        end
    end
    return boundary_nodes
end

function construct_local_regions(grid::Grid, flipped_cells_num, n, node_to_cells)
    flipped_cells = getcells(grid, flipped_cells_num)
    regions = Vector{Set{Quadrilateral}}()
    for start_cell in flipped_cells
        queue = Tuple{Quadrilateral, Int}[(start_cell, 0)]
        queue_head = 1
        current_region = Set{Quadrilateral}([start_cell])
        while queue_head <= length(queue)
            cell, level = queue[queue_head]
            queue_head += 1
            level ≥ n && continue
            for node in cell.nodes
                for neighbor in node_to_cells[node]
                    neighbor == cell && continue
                    if neighbor ∉ current_region
                        push!(current_region, neighbor)
                        push!(queue, (neighbor, level + 1))
                    end
                end
            end
        end

        merged = false
        for region in regions
            if !isdisjoint(region, current_region)
                union!(region, current_region)
                merged = true
                break
            end
        end
        if !merged
            push!(regions, current_region)
        end
    end
    return regions
end

function construct_regions_and_BDs(grid, node_to_cells,regions)
    boundaries = []
    for region in regions
        boundary_nodes = find_boundary_nodes(grid,region, node_to_cells)
        push!(boundaries, boundary_nodes)
    end
    return boundaries
end

function create_local_problem(region_cells, boundary_nodes, cell_to_index)
    region_nodes = Int[]
    cells_idex = Int[]
    for cell in region_cells
        append!(region_nodes, cell.nodes)
    end
    region_nodes = unique!(sort!(region_nodes))
    node_map = OrderedDict{Int, Int}()
    cell_map = OrderedDict{Int, Int}()
    inverse_node_map = Dict{Int, Int}()
    for (i, cell) in enumerate(region_cells)
        cell_index = cell_to_index[cell]
        push!(cells_idex, cell_index)
        cell_map[i] = cell_index
    end

    for (i, node) in enumerate(region_nodes)
        node_map[i] = node
        inverse_node_map[node] = i
    end
    boundary_nodes_vec = collect(boundary_nodes)
    return LocalProblem(region_cells, cells_idex, boundary_nodes_vec, cell_map, node_map,inverse_node_map)
end

function create_local_problems(grid, regions, boundaries)
    local_problems = Vector{LocalProblem}(undef, length(regions))
    cell_to_index = Dict(cell => i for (i, cell) in enumerate(grid.cells))
    for (i, (region, bd)) in enumerate(zip(regions, boundaries))
        local_problems[i] = create_local_problem(region, bd, cell_to_index)
    end
    return local_problems
end

function create_subgrid(grid::Grid, local_problem::LocalProblem)
    local_cells = local_problem.cells
    node_map = local_problem.node_map
    inverse_node_map = local_problem.inverse_node_map
    local_coordinate = [getnodes(grid, value) for value in values(node_map)]
    local_cells_subgrid = Vector{typeof(first(local_cells))}(undef, length(local_cells))
    for (i, cell) in enumerate(local_cells)
        nodes_local = [inverse_node_map[node] for node in cell.nodes]
        local_cells_subgrid[i] = typeof(cell)(tuple(nodes_local...))
    end
    subgrid = Grid(local_cells_subgrid, local_coordinate)
    return subgrid
end

function refresh_subgrid!(subgrid::Grid, grid::Grid, local_problem::LocalProblem)
    for (local_node, global_node) in local_problem.node_map
        subgrid.nodes[local_node] = grid.nodes[global_node]
    end
    return subgrid
end

function rebuild_local_problems(grid, candidates, neighbors, node_to_cells, problems)
    regions = construct_local_regions(grid, candidates, neighbors, node_to_cells)
    for problem in problems
        region = copy(problem.cells)
        i = 1
        while i <= length(regions)
            if isdisjoint(region, regions[i])
                i += 1
            else
                union!(region, regions[i])
                deleteat!(regions, i)
                i = 1
            end
        end
        push!(regions, region)
    end
    boundaries = construct_regions_and_BDs(grid, node_to_cells, regions)
    return create_local_problems(grid, regions, boundaries)
end

function create_dof_map(dh_local, dh_global, local_problem)
    dof_map = OrderedDict{Int,Int}()
    cell_map = local_problem.cell_map
    for(local_cell, global_cell) in cell_map
        local_dofs = celldofs(dh_local, local_cell)
        global_dofs = celldofs(dh_global, global_cell)
        for(local_dofs, global_dofs) in zip(local_dofs, global_dofs)
            if local_dofs in keys(dof_map)
                continue
            end
            dof_map[local_dofs] = global_dofs
        end
    end
    return dof_map
end

struct LocalSolverCache{GridType, DHU, DHV, DHA, DofMap, SparseMatrix}
    cells_idex::Vector{Int}
    subgrid::GridType
    dh_u::DHU
    dh_v::DHV
    dh_a::DHA
    dof_map::DofMap
    M::SparseMatrix
    K::SparseMatrix
end

function create_local_solver_cache(subgrid, interpolation, dh_u_global, local_problem)
    dh_u_local, dh_v_local, dh_a_local = create_dh(subgrid, interpolation)
    dof_map = create_dof_map(dh_u_local, dh_u_global, local_problem)
    M = allocate_matrix(dh_u_local)
    K = allocate_matrix(dh_u_local)
    return LocalSolverCache(copy(local_problem.cells_idex), subgrid, dh_u_local, dh_v_local, dh_a_local,
        dof_map, M, K)
end

function local_region_value(dh_u_local, dh_v_local, dh_a_local, u_global, v_global, a_global, dof_map)
    u_local = zeros(ndofs(dh_u_local))
    v_local = zeros(ndofs(dh_v_local))
    a_local = zeros(ndofs(dh_a_local))
    for(local_dofs, global_dofs) in dof_map
        u_local[local_dofs] = u_global[global_dofs]
        v_local[local_dofs] = v_global[global_dofs]
        a_local[local_dofs] = a_global[global_dofs]
    end
    return u_local, v_local, a_local
end




function Mapping_variables(u_nextstep_global, v_nextstep_global, a_nextstep_global, u_nextstep_local, v_nextstep_local, a_nextstep_local,VariablesGps_local, VariablesGps, J2PlasticityGps_local, J2PlasticityGps, dof_map, local_problem)
    cell_map = local_problem.cell_map
    for(local_cell, global_cell) in cell_map
        VariablesGps[:,global_cell] =  deepcopy(VariablesGps_local[:,local_cell])
        J2PlasticityGps[:,global_cell] =  deepcopy(J2PlasticityGps_local[:,local_cell])
    end
    for(local_dofs, global_dofs) in dof_map
        u_nextstep_global[global_dofs] = u_nextstep_local[local_dofs]
        v_nextstep_global[global_dofs] = v_nextstep_local[local_dofs]
        a_nextstep_global[global_dofs] = a_nextstep_local[local_dofs]
    end
    return nothing
end

function Mapping_grid!(grid, subgrid, local_problem)
    node_map = local_problem.node_map
    for(local_node, global_node) in node_map
        new_Coord = subgrid.nodes[local_node].x
        grid.nodes[global_node] = Node((new_Coord[1], new_Coord[2]))
    end
end
