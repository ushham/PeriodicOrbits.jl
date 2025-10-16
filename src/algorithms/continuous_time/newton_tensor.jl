"""
    Used singular value decomposition to find the solution to`A Δx = g`, the linearised UPO problem. 

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library, tangent linear system of the model.
    - `x_i::Vector{AbstractFloat}`: Initial condition or initial guess for finding the UPO.
    - `t::AbstractFloat`: Initial guess of the period of the UPO.
    - `A_w::Matrix{AbstractFloat}`: Matrix defining the left hand side of the linear UPO problem `A Δx=g`.
    - `V::Adjoint{AbstractFloat, Matrix{AbstractFloat}}`: The value `V*` in `U Σ V* = A`.
    - `ell1::Vector{AbstractFloat}`: The value `Δx` in the linear problem `A Δx=g`.
    - `δ::AbstractFloat`: Defines the magnitude of purturbations.
    - `ndim::Int`: Dimension of the system.
    
    # Returns
    `Matrix{Float64}`: The 9 possible permutations of derivatives of quadratic terms of the UPO newton minimisation step.

"""
function tensor_correction(;
        tds::TangentDynamicalSystem, 
        x_i::Vector{T}, 
        t::T,
        A_w::Matrix{T},
        V::Adjoint{T, Matrix{T}}, 
        ell1::Vector{T}, 
        δ::T,
        ndim::Int
    ) where {T<:AbstractFloat}

    v_ell = V * ell1

    # Integration of linear system
    v_basis = Matrix{Float64}(undef, ndim, 9)

    v_basis[:, 1:3] .= V[1:end-1, end-1]
    v_basis[:, 1:1] .= integrate_tgls(tds, x_i .+ δ * V[1:ndim, end-1], t=t + δ * V[end, end-1], basis=v_basis[:, 1:1], return_x=false)
    v_basis[:, 2:2] .= integrate_tgls(tds, x_i .+ δ * V[1:ndim, end], t=t + δ * V[end, end], basis=v_basis[:, 2:2], return_x=false)
    v_basis[:, 3:3] .= integrate_tgls(tds, x_i .+ δ * v_ell[1:ndim], t=t + δ * v_ell[end], basis=v_basis[:, 3:3], return_x=false)

    v_basis[:, 4:6] .= V[1:end-1, end]
    v_basis[:, 4:4] .= integrate_tgls(tds, x_i .+ δ * V[1:ndim, end-1], t=t + δ * V[end, end-1], basis=v_basis[:, 4:4], return_x=false)
    v_basis[:, 5:5] .= integrate_tgls(tds, x_i .+ δ * V[1:ndim, end], t=t + δ * V[end, end], basis=v_basis[:, 5:5], return_x=false)
    v_basis[:, 6:6] .= integrate_tgls(tds, x_i .+ δ * v_ell[1:ndim], t=t + δ * v_ell[end], basis=v_basis[:, 6:6], return_x=false)

    v_basis[:, 7:9] .= v_ell[1:end-1]
    v_basis[:, 7:7] .= integrate_tgls(tds, x_i .+ δ * V[1:ndim, end-1], t=t + δ * V[end, end-1], basis=v_basis[:, 7:7], return_x=false)
    v_basis[:, 8:8] .= integrate_tgls(tds, x_i .+ δ * V[1:ndim, end], t=t + δ * V[end, end], basis=v_basis[:, 8:8], return_x=false)
    v_basis[:, 9:9] .= integrate_tgls(tds, x_i .+ δ * v_ell[1:ndim], t=t + δ * v_ell[end], basis=v_basis[:, 9:9], return_x=false)


    # Construction of the derivatives
    A_vN = A_w * V[:, end-1]
    A_vN1 = A_w * V[:, end]
    A_d_l = A_w * ell1

    v_basis[:, 1:1] .= 1 / δ .* (v_basis[:, 1:1] .- A_vN[1:end-1])
    v_basis[:, 2:2] .= 1 / δ .* (v_basis[:, 2:2] .- A_vN[1:end-1])
    v_basis[:, 3:3] .= 1 / δ .* (v_basis[:, 3:3] .- A_vN[1:end-1])

    v_basis[:, 4:4] .= 1 / δ .* (v_basis[:, 4:4] .- A_vN1[1:end-1])
    v_basis[:, 5:5] .= 1 / δ .* (v_basis[:, 5:5] .- A_vN1[1:end-1])
    v_basis[:, 6:6] .= 1 / δ .* (v_basis[:, 6:6] .- A_vN1[1:end-1])

    v_basis[:, 7:7] .= 1 / δ .* (v_basis[:, 7:7] .- A_d_l[1:end-1])
    v_basis[:, 8:8] .= 1 / δ .* (v_basis[:, 8:8] .- A_d_l[1:end-1])
    v_basis[:, 9:9] .= 1 / δ .* (v_basis[:, 9:9] .- A_d_l[1:end-1])

    return v_basis
end


"""
    Inplace function to describe a system of two equations of the quadratic terms of the UPO newton minimisation step. 

    # Arguments
    - `x::Vector{AbstractFloat}`: Initial condition or initial guess .
    - `_ell::Vector{AbstractFloat}`: The value `Δx` in the linear problem `A Δx=g`.
    - `coefs::Matrix{AbstractFloat}`: The 9 possible permutations of derivatives of quadratic terms of the UPO newton minimisation step.
    - `g_prime:Vector{AbstractFloat}`: Right hand side vector defined in the linear problem `U* g`.
    - `U::Matrix{AbstractFloat}`: The value `U` in `U Σ V* = A`.
    - `Σ::Vector{AbstractFloat}`: The value `Σ` in `U Σ V* = A`.
    
    # Returns
    `nothing`

"""
function tensor_sub_system!(
        x::Vector{T},
        _ell::Vector{T},
        coefs::Matrix{T},
        g_prime::Vector{T}, 
        U::Matrix{T}, 
        Σ::Vector{T}
        ) where {T<:AbstractFloat}

    nl_terms_1 = ((U[1:end-1, end-1] ⋅ coefs[:, 1]) * _ell[1] * _ell[1]
                + (U[1:end-1, end-1] ⋅ coefs[:, 5]) * _ell[2] * _ell[2]
                + (U[1:end-1, end-1] ⋅ (coefs[:, 4] .+ coefs[:, 2])) * _ell[1] * _ell[2]
                + (U[1:end-1, end-1] ⋅ (coefs[:, 3] .+ coefs[:, 7])) * _ell[1]
                + (U[1:end-1, end-1] ⋅ (coefs[:, 8] .+ coefs[:, 6])) * _ell[2]
                + (U[1:end-1, end-1] ⋅ coefs[:, 9]))

    nl_terms_2 = ((U[1:end-1, end] ⋅ coefs[:, 1]) * _ell[1] * _ell[1]
                + (U[1:end-1, end] ⋅ coefs[:, 5]) * _ell[2] * _ell[2]
                + (U[1:end-1, end] ⋅ (coefs[:, 4] .+ coefs[:, 2])) * _ell[1] * _ell[2]
                + (U[1:end-1, end] ⋅ (coefs[:, 3] .+ coefs[:, 7])) * _ell[1]
                + (U[1:end-1, end] ⋅ (coefs[:, 8] .+ coefs[:, 6])) * _ell[2]
                + (U[1:end-1, end] ⋅ coefs[:, 9]))
    
    x[1] = Σ[end-1] * _ell[1] + 1 / 2 * nl_terms_1 - g_prime[end-1]
    x[2] = Σ[end] * _ell[2] + 1 / 2 * nl_terms_2 - g_prime[end]
    return nothing

end


"""
    Finds the roots of the subsystem defined by `tensor_sub_system!`. 

    # Arguments
    - `subsystem::Function`: Describes a system of two equations of the quadratic terms of the UPO newton minimisation step. 
    - `max_its::Int`: Maximum number of attempts to find a minimum starting from a random initial condition.
    - `coefs::Matrix{AbstractFloat}`: The 9 possible permutations of derivatives of quadratic terms of the UPO newton minimisation step.
    - `g_prime:Vector{AbstractFloat}`: Right hand side vector defined in the linear problem `U* g`.
    - `U::Matrix{AbstractFloat}`: The value `U` in `U Σ V* = A`.
    - `Σ::Vector{AbstractFloat}`: The value `Σ` in `U Σ V* = A`.
    
    # Returns
    `Vector{AbstractFloat}`: Values that minimises `tensor_sub_system!`.

"""
function roots_of_tensor_correction(;
        subsystem::Function, 
        max_its::Int,
        coefs::Matrix{T},
        g_prime::Vector{T}, 
        U::Matrix{T}, 
        Σ::Vector{T}
    ) where {T<:AbstractFloat}

    found_roots = zeros(max_its, 2)
    
    func_closure = (err, x) -> subsystem(err, x, coefs, g_prime, U, Σ)

    iterations = 1
    total_loops = 0
    while (iterations < max_its+1) & (total_loops < max_its * 1e3)
        ic = randn(2) * 10
        r_test = nlsolve(func_closure, ic)
        if r_test.f_converged
            found_roots[iterations, :] .= r_test.zero
            iterations += 1
        end
        total_loops += 1
    end

    if iterations == 1
        output = [0., 0.]
    else
        error = Array{Float64}(undef, iterations-1)

        for i in 1:iterations-1
            x = [0., 0.]
            func_closure(x, found_roots[i, :])
            error[i] = norm(x)
        end
        output = found_roots[argmin(error), :]
    end
    return output 
end


"""
    Used singular value decomposition to find the solution to`A Δx = g`, the linearised UPO problem. 

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library, tangent linear system of the model.
    - `tds_one::TangentDynamicalSystem`: As in the `DynamicalSystems` library, tangent linear system of the model with only a single basis vector that is integrated.
    - `x_i::Vector{AbstractFloat}`: Initial condition or initial guess for finding the UPO.
    - `t::AbstractFloat`: Initial guess of the period of the UPO.
    - `ndim::Int`: Dimension of the system.
    - `s_x::Vector{AbstractFloat}`: Vector of the difference between the initial guess `x_i`, and the point in the phase space after integration time of `t` from the initial point `x_i`.
    - `lhs_mat::Matrix{AbstractFloat}`: Matrix `A` that describes the linearised UPO problem. This variable is over written so any matrix of the correct dimension can be passed.
    - `rhs_vec::Vector{AbstractFloat}`: Vector `g` that describes the linearised UPO problem. This variable is over written so any vector of the correct dimension can be passed.
    - `f_x::Array{AbstractFloat}`: The tendencies evaluated at the initial point `x_i`, this variable is over written so any vector of the correct dimension can be passed.
    - `f_s_x::Array{AbstractFloat}`: The tendencies evaluated at the point in phase space defined by the initial point `x_i` integrated for time `t`, this variable is over written so any vector of the correct dimension can be passed.
    - `f::Function`: Tendencies of the model `dx/dt=f(x)`.
    - `δ::AbstractFloat`: Defines the magnitude of purturbations.
    - `max_its::Int`: Maximum number of attempts to find a minimum starting from a random initial condition.
    
    # Returns
    `Vector{AbstractFloat}`: Correction step for the quadratic Newton step for finding UPOs.

"""
function tensor_problem(;
        tds::TangentDynamicalSystem,
        tds_one::TangentDynamicalSystem, 
        x_i::Vector{T},
        t::T,
        ndim::Int,
        s_x::Vector{T},
        lhs_mat::Matrix{T},
        rhs_vec::Vector{T},
        f_x::Array{T},
        f_s_x::Array{T},
        f::Function,
        delta::T,
        max_its::Int
    ) where {T<:AbstractFloat}
    
    # Calculate A (lhs matrix), and g (rhs vector)
    construct_matrix!(
        tds=tds, 
        x_i=x_i,
        t=t,
        ndim=ndim,
        s_x=s_x,
        lhs_mat=lhs_mat,
        rhs_vec=rhs_vec,
        f_x=f_x,
        f_s_x=f_s_x,
        f=f
    )
    
    U, Σ, V = svd(lhs_mat)
    g_prime = transpose(U) * rhs_vec

    # Solving the linear system
    ell1_prime = zeros(Float64, ndim + 1)
    # ell1_prime[1:end-2] .= transpose(U)[1:end-2, 1:end-2] * rhs_vec[1:end-2] ./ Σ[1:end-2]
    ell1_prime[1:end-2] .= Σ[1:end-2].^(-1) .* g_prime[1:end-2]

    # Calculating the 2-dim subsystem
    coefs = tensor_correction(
                tds=tds_one, 
                x_i=x_i,
                t=t, 
                A_w=lhs_mat, 
                V=V, 
                ell1=ell1_prime, 
                δ=delta,
                ndim=ndim)
    
    # Calculating the roots of the subsystem
    roots_of_correction = roots_of_tensor_correction(
                            subsystem=tensor_sub_system!, 
                            max_its=max_its,
                            coefs=coefs, 
                            g_prime=g_prime, 
                            U=U, 
                            Σ=Σ)

    ell1_prime[ndim:end] .= roots_of_correction
    return V * ell1_prime
end