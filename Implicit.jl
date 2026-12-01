function calculate_p(VariablesGps_forNewton_cell, mat, q_point)
    F = VariablesGps_forNewton_cell[q_point].F
    J = det(F)
    ε = 1e-5
    bulk = UNDAMAGED_STIFFNESS * mat.K
    if J > ε
        p = -bulk / 2 * (J - 1 / J)
        ∂p∂J = -bulk / 2 * (1 + 1 / J^2)
    else
        ∂p∂J = -bulk / 2 * (1 + 1 / ε^2)
        p = ∂p∂J * J + bulk / ε
    end
    return p, ∂p∂J, J
end
function calculate_s(r, Δt, Δue::Vector, q_point::Int64, cellvalues_u::CellValues, mat::Material, VariablesGps_cell::SubArray, VariablesGps_forNewton_cell::SubArray, Plasticity_cell::SubArray, Plasticity_forNewton_cell::SubArray)
    G = mat.G
    Ep = mat.Ep
    σyᵏ = Plasticity_cell[q_point].σy
    γᵏ = Plasticity_cell[q_point].γ
    s₀_laststep = VariablesGps_cell[q_point].s₀
    Δur = (function_value(cellvalues_u, q_point, Δue))[1]
    Lₘ = function_gradient(cellvalues_u, q_point, Δue)
    L = axisymmetric_gradient(Lₘ, Δur / r)
    B = inv(one(L) - 0.5 * L)
    L_half = L ⋅ B

    D = symmetric(L_half)
    W = skew(L_half)
    s₀ᵗ = s₀_laststep + 2 * G * dev(D) + W ⋅ s₀_laststep - s₀_laststep ⋅ W
    Φ = 3/2 * s₀ᵗ ⊡ s₀ᵗ - σyᵏ^2
    if Φ <= 0
        s₀ᵏ⁺¹ = s₀ᵗ
        σyᵏ⁺¹ = σyᵏ
        γᵏ⁺¹ = γᵏ
        scale = 1.0
        radial_correction = 0.0
        N = zero(s₀ᵗ)
    else
        Λ = sqrt(3/2 * s₀ᵗ ⊡ s₀ᵗ)
        γ_hat = sqrt(3/2) * (Λ - σyᵏ)/(3G+Ep)
        Δϵₚ = sqrt(2/3)*γ_hat
        scale = 1 - 3G * Δϵₚ / Λ
        s₀ᵏ⁺¹ = scale * s₀ᵗ
        σyᵏ⁺¹ = σyᵏ + Ep * Δϵₚ
        γᵏ⁺¹ = γ_hat / Δt
        radial_correction = (3G / (3G + Ep)) * (σyᵏ / Λ)
        N = s₀ᵗ / norm(s₀ᵗ)
    end

    sᵏ⁺¹ = UNDAMAGED_STIFFNESS * s₀ᵏ⁺¹
    VariablesGps_forNewton_cell[q_point].s₀ = s₀ᵏ⁺¹
    VariablesGps_forNewton_cell[q_point].s₀_record = s₀_laststep
    VariablesGps_forNewton_cell[q_point].s0_trial_norm = norm(s₀ᵗ)
    Plasticity_forNewton_cell[q_point] = J2Plasticity(σyᵏ⁺¹, γᵏ⁺¹)
    return sᵏ⁺¹, (; L, B, scale, radial_correction, N)
end

function calculate_stress(r, Δt, Δue::Vector, q_point::Int64, cellvalues_u::CellValues, mat::Material, VariablesGps_cell::SubArray, VariablesGps_forNewton_cell::SubArray, Plasticity_cell::SubArray, Plasticity_forNewton_cell::SubArray)
    p, ∂p∂J, J= calculate_p(VariablesGps_forNewton_cell, mat, q_point)
    sᵏ⁺¹, tangent = calculate_s(r, Δt, Δue, q_point, cellvalues_u, mat, VariablesGps_cell, VariablesGps_forNewton_cell, Plasticity_cell, Plasticity_forNewton_cell)
    σ = -p * diagm(Tensor{2,3}, 1.0) + sᵏ⁺¹
    return σ, J, ∂p∂J, tangent
end

function axisymmetric_gradient(G, hoop)
    return Tensor{2,3}((G[1,1], G[2,1], 0.0,
                        G[1,2], G[2,2], 0.0,
                        0.0, 0.0, hoop))
end

function displacement_basis_gradient(cellvalues_u, q, i, r)
    G = shape_gradient(cellvalues_u, q, i)
    return axisymmetric_gradient(G, shape_value(cellvalues_u, q, i)[1] / r)
end


function assemble_element_tangent!(coords, Δue::Vector, Ke::Matrix, cellvalues_u::CellValues, mat::Material, Δt::Float64, VariablesGps_cell::SubArray, VariablesGps_forNewton_cell::SubArray, Plasticity_cell::SubArray, Plasticity_forNewton_cell::SubArray)
    nbase_u = getnbasefunctions(cellvalues_u)
    gradients = Vector{Tensor{2,3,Float64,9}}(undef, nbase_u)
    for q_point in 1:getnquadpoints(cellvalues_u)
        r = spatial_coordinate(cellvalues_u, q_point, coords)[1]
        s₀_laststep = VariablesGps_cell[q_point].s₀
        weight = 2 * pi * r * getdetJdV(cellvalues_u, q_point)
        σ, J, ∂p∂J, tangent = calculate_stress(r, Δt, Δue, q_point, cellvalues_u,
            mat, VariablesGps_cell, VariablesGps_forNewton_cell, Plasticity_cell, Plasticity_forNewton_cell)
        for i in 1:nbase_u
            gradients[i] = displacement_basis_gradient(cellvalues_u, q_point, i, r)
        end

        L, B, scale, radial_correction, N = tangent
        I = one(L)
        for j in 1:nbase_u
            ∇Nⱼ = gradients[j]
            divNⱼ = tr(∇Nⱼ)
            δL = (I - L) ⋅ ∇Nⱼ
            δL_half = B ⋅ δL ⋅ B
            δW = skew(δL_half)
            δs_trial = 2 * mat.G * dev(symmetric(δL_half)) + δW ⋅ s₀_laststep - s₀_laststep ⋅ δW
            δs = scale * δs_trial - radial_correction * (N ⊡ δs_trial) * N
            δσ = UNDAMAGED_STIFFNESS * δs - (∂p∂J * J * divNⱼ) * I
            δintegrand = divNⱼ * σ - σ ⋅ ∇Nⱼ' + δσ

            for i in 1:nbase_u
                Ke[i, j] += (gradients[i] ⊡ δintegrand) * weight
            end
        end
    end
    return Ke
end

function assemble_element_r!(coords, Δue::Vector, re::Vector, cellvalues_u::CellValues, mat::Material, Δt::Float64, VariablesGps_cell, VariablesGps_forNewton_cell, Plasticity_cell, Plasticity_forNewton_cell)
    nbase_u = getnbasefunctions(cellvalues_u)
    for q_point in 1:getnquadpoints(cellvalues_u)
        dΩᵤ = getdetJdV(cellvalues_u, q_point)
        r = spatial_coordinate(cellvalues_u, q_point, coords)[1]
        σ,_,_,_ = calculate_stress(r, Δt, Δue, q_point, cellvalues_u, mat,VariablesGps_cell, VariablesGps_forNewton_cell, Plasticity_cell, Plasticity_forNewton_cell)
        for i in 1:nbase_u
            ∇Nᵢ = displacement_basis_gradient(cellvalues_u, q_point, i, r)
            re[i] += ∇Nᵢ ⊡ σ  * 2 * pi * r * dΩᵤ
        end
    end
    return re
end

function assemble_tangent!(u_record::Vector, u_nextstep::Vector, K::SparseMatrixCSC, cellvalues_u::CellValues, dh::DofHandler, mat::Material, Δt::Float64, VariablesGps, VariablesGps_forNewton, J2PlasticityGps, J2PlasticityGps_forNewton)
    nbase = getnbasefunctions(cellvalues_u)
    Ke = zeros(nbase, nbase)
    assembler = start_assemble(K)
    for (i, cell) in enumerate(CellIterator(dh))
        reinit!(cellvalues_u, cell)
        fill!(Ke, 0)
        eldofs = celldofs(cell)
        ue_record = u_record[eldofs]
        ue = u_nextstep[eldofs]
        Δue = ue - ue_record
        VariablesGps_forNewton_cell = @view VariablesGps_forNewton[:, i]
        VariablesGps_cell = @view VariablesGps[:, i]
        Plasticity_forNewton_cell = @view J2PlasticityGps_forNewton[:, i]
        Plasticity_cell = @view J2PlasticityGps[:, i]
        coords = getcoordinates(dh.grid, i)
        assemble_element_tangent!(coords, Δue, Ke, cellvalues_u, mat, Δt, VariablesGps_cell, VariablesGps_forNewton_cell, Plasticity_cell, Plasticity_forNewton_cell)
        assemble!(assembler, eldofs, Ke)
    end
    return K
end

function assemble_global_r(u_record::Vector, u_nextstep::Vector, ū_nextstep::Vector, M::SparseMatrixCSC, cellvalues_u::CellValues, dh::DofHandler, mat::Material, Δt::Float64, VariablesGps::Matrix, VariablesGps_forNewton::Matrix, J2PlasticityGps, J2PlasticityGps_forNewton)
    nbase = getnbasefunctions(cellvalues_u)
    r = zeros(ndofs(dh))
    re = zeros(nbase)
    for (i, cell) in enumerate(CellIterator(dh))
        reinit!(cellvalues_u, cell)
        fill!(re, 0)
        eldofs = celldofs(cell)
        ue_record = u_record[eldofs]
        ue = u_nextstep[eldofs]
        Δue = ue - ue_record
        VariablesGps_forNewton_cell = @view VariablesGps_forNewton[:, i]
        VariablesGps_cell = @view VariablesGps[:, i]
        Plasticity_forNewton_cell = @view J2PlasticityGps_forNewton[:, i]
        Plasticity_cell = @view J2PlasticityGps[:, i]
        coords = getcoordinates(dh.grid, i)
        assemble_element_r!(coords, Δue, re, cellvalues_u, mat, Δt, VariablesGps_cell, VariablesGps_forNewton_cell, Plasticity_cell, Plasticity_forNewton_cell)
        r[eldofs] += re
    end
    r += M * (u_nextstep - ū_nextstep) * (4 / (Δt)^2)
    return r
end
function calculate_F_cell!(coords, δue::Vector, cellvalues_u::CellValues, VariablesGps_forNewton_cell::SubArray, reference_radii)
    for q_point in 1: getnquadpoints(cellvalues_u)
        R_ref = reference_radii[q_point]
        r_next = spatial_coordinate(cellvalues_u, q_point, coords)[1] +
            function_value(cellvalues_u, q_point, δue)[1]
        Fᵏ = VariablesGps_forNewton_cell[q_point].F
        Fᵏ_temp = Tensor{2,2}((
                    Fᵏ[1,1],Fᵏ[2,1],
                    Fᵏ[1,2], Fᵏ[2,2]))
        ∇u = function_gradient(cellvalues_u, q_point, δue)
        f = one(∇u) + ∇u
        Fᵏ⁺¹_temp = f ⋅ Fᵏ_temp
        Fᵏ⁺¹ = Tensor{2,3}((
            Fᵏ⁺¹_temp[1,1], Fᵏ⁺¹_temp[2,1],  0.0,
            Fᵏ⁺¹_temp[1,2],  Fᵏ⁺¹_temp[2,2], 0.0,
            0.0,         0.0,         r_next / R_ref))
        VariablesGps_forNewton_cell[q_point].F = Fᵏ⁺¹
    end
    return nothing
end
function update_grid!(uᵏ::Vector, uᵏ⁺¹::Vector, dh::DofHandler, grid::Grid, cellvalues_u::CellValues, VariablesGps_forNewton::Matrix, reference_radii)
    c = similar(grid.nodes)
    δu = uᵏ⁺¹  - uᵏ
    for (i, cell) in enumerate(CellIterator(dh))
        reinit!(cellvalues_u,cell)
        eldofs = celldofs(cell)
        δue = δu[eldofs]
        coords = getcoordinates(grid, i)
        radii = @view reference_radii[:, i]
        VariablesGps_forNewton_cell = @view VariablesGps_forNewton[:,i]
        nodes_indices = grid.cells[i].nodes
        calculate_F_cell!(coords, δue, cellvalues_u, VariablesGps_forNewton_cell, radii)
        Update_NodesCoord_cell!(c, nodes_indices, δue, coords)
    end
    copyto!(grid.nodes, c)
    return nothing

end

const LOCAL_NEWTON_TANGENT_INTERVAL = 3

function solve_newton!(u, previous_u, predictor, step, grid, ch, M, K, cellvalues,
        dh, dt, mat, gp, plastic, reference_radii)
    free = Ferrite.free_dofs(ch)
    u[free] = previous_u[free]
    work_gp = deepcopy(gp)
    work_plastic = copy(plastic)
    update_grid!(previous_u, u, dh, grid, cellvalues, work_gp, reference_radii)
    r = assemble_global_r(previous_u, u, predictor, M, cellvalues, dh, mat, dt,
        gp, work_gp, plastic, work_plastic)[free]
    residual = norm(r)
    threshold = 1e-3 * sqrt(length(free))
    iterations = 0
    u_old = similar(u)
    M_active = M[free, free]
    factor = nothing
    refresh = true
    while residual >= threshold && iterations < 999
        if refresh || mod(iterations, LOCAL_NEWTON_TANGENT_INTERVAL) == 0
            assemble_tangent!(previous_u, u, K, cellvalues, dh, mat, dt,
                gp, work_gp, plastic, work_plastic)
            factor = lu(M_active * (4 / dt^2) + K[free, free])
        end
        correction = -(factor \ r)
        u_old .= u
        u[free] += correction
        update_grid!(u_old, u, dh, grid, cellvalues, work_gp, reference_radii)
        r = assemble_global_r(previous_u, u, predictor, M, cellvalues, dh, mat, dt,
            gp, work_gp, plastic, work_plastic)[free]
        previous_residual = residual
        residual = norm(r)
        refresh = residual > 0.8 * previous_residual
        iterations += 1
    end

    (residual < threshold || (isempty(free) && iszero(residual))) ||
        error("Newton failed at step $step after $iterations updates (residual $residual)")
    gp .= work_gp
    plastic .= work_plastic
    return nothing
end
