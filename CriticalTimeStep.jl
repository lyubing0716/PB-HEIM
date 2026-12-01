function Compute_Dmat(q_point,  VariablesGps_cell, Plasticity_cell, mat, Δt_laststep)
    Ep = mat.Ep
    G = mat.G
    I = one(SymmetricTensor{2,3})
    𝕀 = one(SymmetricTensor{4,3})
    𝕀_dev = 𝕀 - 1/3 * I ⊗ I
    Dmat = 2 * mat.G * 𝕀_dev
    s₀ = VariablesGps_cell[q_point].s₀
    s0_trial_norm = VariablesGps_cell[q_point].s0_trial_norm
    γ_hat = Plasticity_cell[q_point].γ * Δt_laststep
    if s0_trial_norm != 0
        N = (s₀)/norm(s₀)
        Dmat -= 4 * G^2 * N ⊗ N / (2G + 2/3 *Ep) + 4*G^2 * γ_hat / s0_trial_norm *(𝕀_dev - N ⊗ N)
    end
    return Dmat
end

function CriticalTimeStep_u(VariablesGps, J2PlasticityGps, cellvalues_u::CellValues, dh_u::DofHandler, mat::Material, grid::Grid, FlipElem_record, Δt_laststep)
    nbase_u = getnbasefunctions(cellvalues_u)
    ρ = mat.ρ
    Me = zeros(nbase_u,nbase_u)
    Ke = zeros(nbase_u,nbase_u)
    λ = zeros(getncells(grid))
    for (i, cell) in enumerate(CellIterator(dh_u))
        reinit!(cellvalues_u,cell)
        fill!(Me,0)
        fill!(Ke,0)
        VariablesGps_cell = @view VariablesGps[:, i]
        Plasticity_cell = @view J2PlasticityGps[:, i]
        coords = getcoordinates(dh_u.grid, i)
        for q_point in 1:getnquadpoints(cellvalues_u)
            J = det(VariablesGps_cell[q_point].F)
            s₀ = VariablesGps_cell[q_point].s₀
            s₀_record = VariablesGps_cell[q_point].s₀_record
            s = UNDAMAGED_STIFFNESS * s₀
            Dmat = Compute_Dmat(q_point, VariablesGps_cell, Plasticity_cell, mat, Δt_laststep)
            if J>1
                p = -UNDAMAGED_STIFFNESS * mat.K/2 *(J-1/J)
                ∂p∂J = - UNDAMAGED_STIFFNESS * mat.K/2 *(1+1/J^2)
            else
                p = - mat.K/2 *(J-1/J)
                ∂p∂J = - mat.K/2 *(1+1/J^2)
            end
            σ = -p * diagm(Tensor{2,3}, 1.0) + s
            dΩᵤ = getdetJdV(cellvalues_u, q_point)
            r = spatial_coordinate(cellvalues_u, q_point, coords)[1]
            for i in 1:nbase_u
                δv = shape_value(cellvalues_u, q_point, i)
                ∇Nᵢ = displacement_basis_gradient(cellvalues_u, q_point, i, r)
                for j in 1:nbase_u
                    divNⱼ = shape_divergence(cellvalues_u, q_point, j)
                    δu = shape_value(cellvalues_u, q_point, j)
                    ∇Nⱼ = displacement_basis_gradient(cellvalues_u, q_point, j, r)
                    skew_∇Nⱼ = 1/2 *(∇Nⱼ - ∇Nⱼ')
                    Me[i, j] += ρ *(δv ⋅ δu) * 2 * pi * r * dΩᵤ
                    Ke[i, j] += (divNⱼ * (∇Nᵢ⊡ σ) - ∇Nᵢ⊡ (σ ⋅ ∇Nⱼ') - J *∂p∂J * tr(∇Nᵢ) * divNⱼ + UNDAMAGED_STIFFNESS * ∇Nᵢ ⊡ (Dmat ⊡ (1/2*(∇Nⱼ + ∇Nⱼ'))) + UNDAMAGED_STIFFNESS * ∇Nᵢ ⊡ (skew_∇Nⱼ ⋅ s₀_record - s₀_record ⋅ skew_∇Nⱼ)) * 2 * pi * r * dΩᵤ
                end
            end
        end
        Me = sum(Me, dims = 2)
        Me = diagm(Me[:])
        a = Me\Ke
        a[a.<0] .= -(a[a.<0])
        if i in FlipElem_record
            λ[i] = 0.
        else
            λ[i] = maximum(sum(a, dims = 2))
        end
    end
    Δtᵤᴸᴮ = 2/sqrt(maximum(λ))
    return Δtᵤᴸᴮ
end
