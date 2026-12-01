function Compute_Volumetric_Stress(q_point::Int64, VariablesGps_cell::SubArray, mat::Material)
    F = VariablesGps_cell[q_point].F
    J = det(F)
    if J>1
        p = -UNDAMAGED_STIFFNESS * mat.K/2 *(J-1/J)
    else
        p = - mat.K/2 *(J-1/J)
    end

    return p
end

function Compute_Deviatoric_Stress(Δt::Float64, q_point::Int64, Plasticity_cell::SubArray,VariablesGps_cell::SubArray, mat::Material)
    G = mat.G
    Ep = mat.Ep
    s₀ᵏ = VariablesGps_cell[q_point].s₀
    σyᵏ = Plasticity_cell[q_point].σy
    γᵏ = Plasticity_cell[q_point].γ

    L_half = VariablesGps_cell[q_point].L

    D_half = 1/2 * (L_half + L_half')
    W_half = 1/2 * (L_half - L_half')
    D_half_dev = dev(D_half)
    ṡ₀_half = 2 * G * D_half_dev
    Δs₀ = ṡ₀_half * Δt
    s₀ᵗ = s₀ᵏ + Δs₀ + (s₀ᵏ ⋅ W_half + (s₀ᵏ ⋅ W_half)')*Δt
    σyᵗ = σyᵏ
    γᵗ = γᵏ
    Φ = 3/2 * s₀ᵗ ⊡ s₀ᵗ - σyᵗ^2
    if Φ <= 0
        s₀ᵏ⁺¹ = s₀ᵗ
        σyᵏ⁺¹ = σyᵗ
        γᵏ⁺¹ = γᵗ
    else
        Λ = sqrt(3/2 * s₀ᵗ ⊡ s₀ᵗ)
        γ_hat = sqrt(3/2) * (Λ - σyᵗ)/(3G+Ep)
        Δϵₚ = sqrt(2/3)*γ_hat
        s₀ᵏ⁺¹ = (1 - 3G * Δϵₚ / Λ) * s₀ᵗ
        σyᵏ⁺¹ = σyᵗ + Ep * Δϵₚ
        γᵏ⁺¹ = γ_hat / Δt
    end
    sᵏ⁺¹ = UNDAMAGED_STIFFNESS * s₀ᵏ⁺¹
    VariablesGps_cell[q_point].s₀_record = s₀ᵏ
    VariablesGps_cell[q_point].s₀ = s₀ᵏ⁺¹
    VariablesGps_cell[q_point].s0_trial_norm = norm(s₀ᵗ)
    Plasticity_cell[q_point] = J2Plasticity(σyᵏ⁺¹, γᵏ⁺¹)
    return sᵏ⁺¹
end

function Constitutive_driver(Δt::Float64, mat::Material, q_point::Int64, Plasticity_cell::SubArray, VariablesGps_cell::SubArray)
    p = Compute_Volumetric_Stress(q_point, VariablesGps_cell, mat)
    s = Compute_Deviatoric_Stress(Δt, q_point, Plasticity_cell, VariablesGps_cell, mat)
    return -p * diagm(Tensor{2,3}, 1.0) + s
end

function assemble_element_Fᵤ!(coords, fe::Vector, cellvalues_u::CellValues, mat::Material,Plasticity_cell::SubArray, VariablesGps_cell::SubArray, Δt::Float64)
    nbase_u = getnbasefunctions(cellvalues_u)
    for q_point in 1:getnquadpoints(cellvalues_u)
        dΩᵤ = getdetJdV(cellvalues_u, q_point)
        r = spatial_coordinate(cellvalues_u, q_point, coords)[1]
        σ = Constitutive_driver(Δt, mat, q_point, Plasticity_cell, VariablesGps_cell)
        for i in 1:nbase_u
            ∇Nᵢ = displacement_basis_gradient(cellvalues_u, q_point, i, r)
            fe[i] -= (∇Nᵢ ⊡ σ) * 2 * pi * r * dΩᵤ
        end
    end
    return fe
end

function doassemble_Fᵤ(cellvalues_u::CellValues, dh::DofHandler, mat::Material, J2PlasticityGps::Matrix, VariablesGps::Matrix, Δt::Float64)
    Fᵤ = zeros(ndofs(dh))
    nbase_u = getnbasefunctions(cellvalues_u)
    fe = zeros(nbase_u)
    for (i, cell) in enumerate(CellIterator(dh))
        reinit!(cellvalues_u,cell)
        fill!(fe,0)
        eldofs = celldofs(cell)
        VariablesGps_cell = @view VariablesGps[:, i]
        Plasticity_cell = @view J2PlasticityGps[:, i]
        coords = getcoordinates(dh.grid, i)
        assemble_element_Fᵤ!(coords, fe, cellvalues_u, mat, Plasticity_cell, VariablesGps_cell, Δt)
        Fᵤ[eldofs] += fe
    end
    return Fᵤ
end

function symmetrize_lower!(K)
    for i in 1:size(K,1)
        for j in i+1:size(K,1)
            K[i,j] = K[j,i]
        end
    end
end
function doassemble_M_u(M::SparseMatrixCSC, cellvalues_u::CellValues,mat::Material,dh::DofHandler)
    nbase_u = getnbasefunctions(cellvalues_u)
    Me = zeros(nbase_u, nbase_u)
    assembler = start_assemble(M)
    for (i, cell) in enumerate(CellIterator(dh))
        coords = getcoordinates(dh.grid, i)
        reinit!(cellvalues_u,cell)
        fill!(Me,0)
        for q_point in 1:getnquadpoints(cellvalues_u)
            r = spatial_coordinate(cellvalues_u, q_point, coords)[1]
            dΩᵤ = getdetJdV(cellvalues_u, q_point)
            for i in 1:nbase_u
                δv = shape_value(cellvalues_u, q_point, i)
                for j in 1:i
                    δu = shape_value(cellvalues_u, q_point, j)
                    Me[i, j] += mat.ρ *(δv ⋅ δu) * 2 * pi * r * dΩᵤ
                end
            end
        end
        symmetrize_lower!(Me)
        Me = sum(Me, dims = 2)
        Me = diagm(Me[:])
        assemble!(assembler, celldofs(cell), Me)
    end
    return M
end

function Update_F_L_cell!(coords,Δue::Vector, ve_half::Vector, cellvalues_u::CellValues, VariablesGps_cell::SubArray,initial_Coord_cell)
    for q_point in 1:getnquadpoints(cellvalues_u)
        R_ref = initial_Coord_cell[q_point]
        r = spatial_coordinate(cellvalues_u, q_point, coords)[1]
        v_r = (function_value(cellvalues_u, q_point, ve_half))[1]
        Fᵏ = VariablesGps_cell[q_point].F
        Fᵏ_temp = Tensor{2,2}((
                    Fᵏ[1,1],Fᵏ[2,1],
                    Fᵏ[1,2], Fᵏ[2,2]))
        ∇u = function_gradient(cellvalues_u, q_point, Δue)
        f = one(∇u) + ∇u
        Fᵏ⁺¹_temp = f ⋅ Fᵏ_temp
        Fᵏ⁺¹ = Tensor{2,3}((
            Fᵏ⁺¹_temp[1,1], Fᵏ⁺¹_temp[2,1], 0.0,
            Fᵏ⁺¹_temp[1,2],  Fᵏ⁺¹_temp[2,2], 0.0,
            0.0,         0.0,        r / R_ref))

        L_half_temp = function_gradient(cellvalues_u, q_point, ve_half)
        L_half =Tensor{2,3}((
            L_half_temp[1,1], L_half_temp[2,1], 0.0,
            L_half_temp[1,2],  L_half_temp[2,2], 0.0,
            0.0,         0.0,        v_r / r))

        VariablesGps_cell[q_point].L = L_half
        VariablesGps_cell[q_point].F = Fᵏ⁺¹
   end
   return nothing
end


function Update_NodesCoord_cell!(c, nodes_indices, ue::Vector, coords)
    for j in eachindex(nodes_indices)
        old_Coord = coords[j]
        c[nodes_indices[j]] = Node((old_Coord[1] + ue[2j-1], old_Coord[2] + ue[2j]))
    end
    return c
end


function UpdateGrid_and_VariablesGps!(u::Vector,u_nextstep::Vector, v_half::Vector, grid::Grid,
    cellvalues_u::CellValues, dh::DofHandler, VariablesGps::Matrix, initial_Coord)
    c = similar(grid.nodes)
    Δu = u_nextstep - u
    for (i, cell) in enumerate(CellIterator(dh))
        reinit!(cellvalues_u,cell)
        eldofs = celldofs(cell)
        ue = Δu[eldofs]
        ve_half = v_half[eldofs]
        coords = getcoordinates(grid, i)
        nodes_indices = grid.cells[i].nodes
        VariablesGps_cell = @view VariablesGps[:,i]
        initial_Coord_cell = @view initial_Coord[:,i]
        Update_F_L_cell!(coords, ue, ve_half, cellvalues_u, VariablesGps_cell, initial_Coord_cell)
        Update_NodesCoord_cell!(c, nodes_indices, ue, coords)
    end
    copyto!(grid.nodes, c)
    return nothing
end

function detect_flip_candidates!(candidates, displacement, cellvalues, dh, gp, radii)
    empty!(candidates)
    for (e, cell) in enumerate(CellIterator(dh))
        reinit!(cellvalues, cell)
        delta = displacement[celldofs(cell)]
        coords = getcoordinates(cell)
        for q in axes(gp, 1)
            F = gp[q, e].F
            plane_F = Tensor{2,2}((F[1,1], F[2,1], F[1,2], F[2,2]))
            gradient = function_gradient(cellvalues, q, delta)
            next_plane_F = (one(gradient) + gradient) ⋅ plane_F
            r = spatial_coordinate(cellvalues, q, coords)[1]
            next_F = axisymmetric_gradient(next_plane_F, r / radii[q, e])
            J = det(F)
            if (J - det(next_F)) / J >= 0.1
                push!(candidates, e)
                break
            end
        end
    end
    return candidates
end
