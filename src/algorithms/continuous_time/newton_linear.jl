export NewtonLinear

@kwdef struct NewtonLinear{T} <: PeriodicOrbitFinder
    iterations::Int=50
    print_report::Bool=false 
    bounds::Union{Nothing, Dict}=nothing
    solve_kwargs::T = (
        min_norm=1e-10,
        error_flex=2.,
        damping=true,
        damping_α=0.9,
        damping_c=1.,
        damping_ρ=0.9,
        damping_max_steps=100,
        max_period=Inf64
        )
end

function periodic_orbit(tds::TangentDynamicalSystem, ds::CoupledODEs, alg::NewtonLinear, ig::InitialGuess)
    ndim = length(ig.u0)
    ic_T = SVector{ndim+1}([ig.u0; ig.T])

    x = _newton_linear(
            tds = tds,
            ds = ds,
            ic = ic_T,
            alg=alg
        )

    po = x[1:end-1]
    T = x[end]
    #//TODO: Make a proper success check
    if true
        return PeriodicOrbit(ds, po, T)
    else
        return nothing
    end
end




begin
    function objective_function(x::Vector{T})::T where {T<:AbstractFloat}
        return norm(x, 2)^2
    end

    function grad_obj_function(x::Vector{T})::Vector{T} where {T<:AbstractFloat}
        return 2*x
    end
end


function construct_bounds(arr, tup)
    for (ix, val) in tup
        arr[ix] = val
    end
    return arr
end

"""
    Hidden function that allocates variables that are re-used in each loop of the algorithm.

    # Fields
    - `ndim:Int`: Dimension of the dyamical system.
    
    # Returns
    `Tuple{
        
    }`
"""
function _prealocate_variables(ndim)
    s_x = zeros(ndim)
    lhs_mat = zeros(ndim+1, ndim+1)
    rhs_vec = zeros(ndim+1)
    f_x = Array{Float64}(undef, ndim)
    f_s_x = Array{Float64}(undef, ndim)
    return s_x, lhs_mat, rhs_vec, f_x, f_s_x
end

"""
    Calculates the vector that represents the difference between the initial condition and the resulting point in phase space: `x_0 - F(T, x_0)`

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the DynamicalSystems library
    - `x_i::Vector{AbstractFloat}`: Initial condition to begin integration, with the integration time, or period, stored in the last element of the vector.
    - `return_Sx::Bool=false`: Switch to determine if the function returns the position of the final point in phase space, defulats to `false`.

    # Returns
    If `return_Sx` is `true`:
    - `Tuple{Vector{AbstractFloat}, Vector{AbstractFloat}}`: The difference between the initial condition and the resutling point in phase space after integration, and the final point in phase space.
    
    If `return_x` is false:
    - `Vector{AbstractFloat}`: The difference between the initial condition and the resutling point in phase space after integration.
"""
function F_x(
        tds::Union{TangentDynamicalSystem, CoupledODEs},
        x_i::SVector;
        return_Sx::Bool=false
    )

    reinit!(tds, x_i[1:end-1])
    step!(tds, x_i[end], true)

    if return_Sx
        return current_state(tds)[:, 1] - x_i[1:end-1], current_state(tds)[:, 1]
    else
        return current_state(tds)[:, 1] - x_i[1:end-1]
    end
end

"""
    Hidden function that generates a `TangentDynamicalSystem` that contains only one basis vector.

    # Arguments
    - `ls::CoupledODEs`: As in the `DynamicalSystems` library.
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library.
    - `Q0::Union{Nothing, Matrix}=nothing`: Determines the basis of perturbations for the tangent linear system. If `nothing`, a random vector of length one is generated.

    # Returns
    `TangentDynamicalSystem`
"""
function _construct_tds_one_vec(
    ls::CoupledODEs, 
    tds::TangentDynamicalSystem; 
    Q0::Union{Nothing, Matrix}=nothing
    )::TangentDynamicalSystem

    if isnothing(Q0)
        Q0 = rand(dimension(ls), 1)
    end
    return TangentDynamicalSystem(ls, J=tds.J, Q0=Q0)
end


"""
    Inplace function that updates the matrix `A` and the vector `g` in `A Δx = g`, the linearised UPO problem. 

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library, tangent linear system of the model.
    - `x_i::Vector{AbstractFloat}`: Initial condition or initial guess for finding the UPO.
    - `t::AbstractFloat`: Initial guess of the period of the uPO.
    - `ndim::Int`: Dimension of the system.
    - `s_x::Vector{AbstractFloat}`: Vector of the difference between the initial guess `x_i`, and the point in the phase space after integration time of `t` from the initial point `x_i`.
    - `lhs_mat::Matrix{AbstractFloat}`: Matrix `A` that describes the linearised UPO problem. This variable is over written so any matrix of the correct dimension can be passed.
    - `rhs_vec::Vector{AbstractFloat}`: Vector `g` that describes the linearised UPO problem. This variable is over written so any vector of the correct dimension can be passed.
    - `f_x::Array{AbstractFloat}`: The tendencies evaluated at the initial point `x_i`, this variable is over written so any vector of the correct dimension can be passed.
    - `f_s_x::Array{AbstractFloat}`: The tendencies evaluated at the point in phase space defined by the initial point `x_i` integrated for time `t`, this variable is over written so any vector of the correct dimension can be passed.
    - `f::Function`: Tendencies of the model `dx/dt=f(x)`.

    # Returns
    `nothing`

"""
function construct_matrix!(;
        tds::TangentDynamicalSystem, 
        x_i::Vector{T},
        t::T,
        ndim::Int,
        s_x::Vector{T},
        lhs_mat::Matrix{T},
        rhs_vec::Vector{T},
        f_x::Array{T},
        f_s_x::Array{T},
        f::Function
    ) where {T<:AbstractFloat}
    m = Matrix(1.0I, ndim, ndim)
    integrate_tgls!(tds, x_i, s_x, t, m)
    
    f(f_s_x, s_x, current_parameters(tds), t)
    f(f_x, x_i, current_parameters(tds), 0)
    

    lhs_mat[1:ndim, 1:ndim] .= m - I
    lhs_mat[1:ndim, end] .= f_s_x
    lhs_mat[end, 1:ndim] .= f_x

    @. rhs_vec[1:ndim] = x_i - s_x
    rhs_vec[end] = 0
    return nothing
end


"""
    Used singular value decomposition to find the solution to`A Δx = g`, the linearised UPO problem. 

    # Arguments
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library, tangent linear system of the model.
    - `x_i::Vector{AbstractFloat}`: Initial condition or initial guess for finding the UPO.
    - `t::AbstractFloat`: Initial guess of the period of the uPO.
    - `ndim::Int`: Dimension of the system.
    - `s_x::Vector{AbstractFloat}`: Vector of the difference between the initial guess `x_i`, and the point in the phase space after integration time of `t` from the initial point `x_i`.
    - `lhs_mat::Matrix{AbstractFloat}`: Matrix `A` that describes the linearised UPO problem. This variable is over written so any matrix of the correct dimension can be passed.
    - `rhs_vec::Vector{AbstractFloat}`: Vector `g` that describes the linearised UPO problem. This variable is over written so any vector of the correct dimension can be passed.
    - `f_x::Array{AbstractFloat}`: The tendencies evaluated at the initial point `x_i`, this variable is over written so any vector of the correct dimension can be passed.
    - `f_s_x::Array{AbstractFloat}`: The tendencies evaluated at the point in phase space defined by the initial point `x_i` integrated for time `t`, this variable is over written so any vector of the correct dimension can be passed.
    - `f::Function`: Tendencies of the model `dx/dt=f(x)`.

    # Returns
    `Tuple{
        Vector{Float64}, 
        Vector{Float64}
    }`: 
    Given `U Σ V* Δx= A Δx=g`, the inverted linear problem `V(U*g) / Σ`, with the singular values Σ

"""
function svd_problem(;
        tds::TangentDynamicalSystem, 
        x_i::Vector{T},
        t::T,
        ndim::Int,
        s_x::Vector{T},
        lhs_mat::Matrix{T},
        rhs_vec::Vector{T},
        f_x::Array{T},
        f_s_x::Array{T},
        f::Function
    ) where {T<:AbstractFloat}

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
    return V * ((transpose(U) * rhs_vec) ./ Σ), Σ
end

"""
    Line search for finding the optimal step size in the Newton method.

    # Arguments
    - `ds::CoupledODEs`: As in the `DynamicalSystems` library, system of model equations. 
    - `x_i::Vector{AbstractFloat}`: Initial condition or initial guess for finding the UPO.
    - `s_x::Vector{AbstractFloat}`: The point in the phase space after integration time of `t` from the initial point `x_i`.
    - `t::AbstractFloat`: Initial guess of the period of the UPO.
    - `Δx::Vector{AbstractFloat}`: Vector of the correction step.
    - `ndim::Int`: Dimension of the system.
    - `del_x::Vector{AbstractFloat}`: Vector of the difference between the initial guess `x_i`, and the point in the phase space after integration time of `t` from the initial point `x_i`.
    - `max_steps::Int`: Maximum number of iterations of the algorithm.
    - `c::AbstractFloat`: Coefficient of magnitude of initial error.
    - `α::AbstractFloat`: Coefficient of the step size.
    - `ρ::AbstractFloat`: Reduction in magnitude of `α` in each iteration.
    - `max_period::AbstractFloat`: Bound on period of UPO.
    - `obj_func::Function`: Objective function to provide a metric for the error. Defualts to the Euclidian norm.
    - `obj_func_grad::Function`: Derivative of `obj_func`.

    # Returns
    `AbstractFloat`: Coefficient of the step size to apply to the error step.
    `Int`: The number of iterations used to determine this coefficient.
"""
function line_search(;
        ds::CoupledODEs, 
        x_i::Vector{T}, 
        s_x::Vector{T},
        t::T,
        Δx::Vector{T},
        ndim::Int,
        del_x::Vector{T},
        max_steps::Int,
        c::T,
        α::T,
        ρ::T,
        max_period::T,
        obj_func::Function,
        obj_func_grad::Function
    ) where {T<:AbstractFloat}

    integrate_traj!(ds, x_i, s_x, t)

    del_x[1:ndim] .= s_x - x_i
    del_x[end] = Δx[end]
    f_x_0 = obj_func(del_x)

    check = true
    k = 0
    r = c * dot(obj_func_grad(del_x), Δx)
    _α = copy(α)

    while check & (k < max_steps) & ((t + _α .* Δx[end]) < max_period)

        integrate_traj!(ds, x_i .+ _α .* Δx[1:end-1], s_x, max(t + _α .* Δx[end], 1e-5))

        del_x[1:end-1] .= s_x .- (x_i .+ _α .* Δx[1:end-1])
        del_x[end] = _α .* Δx[end]

        if (f_x_0 - obj_func(del_x)) >= _α * r
            check = false
        else
            k += 1
            _α = _α * ρ
        end
    end

    return _α, k
end


function _iterate_problem_linear(;
        tds::TangentDynamicalSystem,
        ds::CoupledODEs,
        x_i::Vector{T},
        ndim::Int,
        s_x::Vector{T},
        lhs_mat::Matrix{T},
        rhs_vec::Vector{T},
        f_x::Array{T},
        f_s_x::Array{T},
        f::Function,
        damping::Bool,
        damping_α::T,
        damping_c::T,
        damping_ρ::T,
        damping_max_steps::Int,
        min_b::Union{Nothing, T},
        max_b::Union{Nothing, T},
        max_period::T
    ) where {T<:AbstractFloat}
    

    Δx, Σ = svd_problem(
        tds=tds, 
        x_i=x_i[1:ndim], 
        t=x_i[end], 
        ndim=ndim, 
        s_x=s_x,
        lhs_mat=lhs_mat,
        rhs_vec=rhs_vec,
        f_x=f_x,
        f_s_x=f_s_x,
        f=f)
        
    η = damping_α
    k = 0

    if damping & (norm(Δx) < norm(x_i[1:ndim]) * 1e2)
        η, k = line_search(
            ds=ds, 
            x_i=x_i[1:ndim], 
            s_x=s_x,
            t=x_i[end],
            Δx=Δx, 
            ndim=ndim,
            del_x=rhs_vec,
            max_steps=damping_max_steps,
            c=damping_c,
            α=damping_α,
            ρ=damping_ρ,
            max_period=max_period,
            obj_func=objective_function,
            obj_func_grad=grad_obj_function
        )
    end

    ic_n = x_i + Δx .* η

    # Bounds on the point
    if !isnothing(min_b)
        ic_n = max.(ic_n, min_b)
    end
    if !isnothing(max_b)
        ic_n = min.(ic_n, max_b)
    end

    # Bound on the minimum period
    ic_n[end] = max(1e-10, ic_n[end])

    Δ = norm(ic_n - x_i)

    return ic_n, Δ, k
end


"""
    Hidden function that controls the Newton method UPO search.
    
    # Argument
    - `tds::TangentDynamicalSystem`: As in the `DynamicalSystems` library, tangent linear system of the model.
    - `ds::CoupledODEs`: As in the `DynamicalSystems` library, the ODEs that describe the system.
    - `ic::Vector{AbstractFloat}`: Initial condition or initial guess for finding the UPO.
    - `iterations::Int`: Maximum number of iterations of the correction steps.
    - `print_report::Bool`: Switch to determine whether a report is printed after algorithm completion.
    - `bounds::Union{Nothing, Dict}`: Bounds on the initial condition.
    - `min_norm::AbstractFloat`: Minimum size of the error, errors under this threshold will stop the algorithm.
    - `error_flex::AbstractFloat`: Multiple of the previous error that the magnitude next error can be. This aims to allow the algorithm to pass through local minima. 
    - `damping::Bool`: Switch for the line search algorithm.
    - `damping_α::AbstractFloat`: Coefficient of the step size in the line search algorithm.
    - `damping_c::AbstractFloat`: Coefficient of magnitude of initial error in the line search algorithm.
    - `damping_ρ::AbstractFloat: Reduction in magnitude of `α` in each iteration in the line search algorithm.
    - `damping_max_steps::Int`: Maximum number of iterations of the line search algorithm.
    - `max_period::AbstractFloat`: Initial guess of the period of the UPO.
    - `tensor_correction::Bool`: Switch to determine if the tensor correction method is used or not.
    - `tensor_auto::Bool`: Switch if the tensor method is automatically used, on condition of the magnitude of the singular values of the linear problem.
    - `tensor_trigger::AbstractFloat`: Threshold of the magnitude of the singular values of the linear problem, when a singular value is smaller than this threshold the tensor correction method is used.
    - `tensor_δ::AbstractFloat`: Defines the magnitude of purturbations in `roots_of_tensor_correction`.
    - `tensor_max_its::Int`: Maximum number of iterations of the tensor correction algorithm.

    # Returns
    - `Array{AbstractFloat}`: Concatination of the point in state space with the period of the UPO.

"""
function _newton_linear(;
        tds::TangentDynamicalSystem,
        ds::CoupledODEs,
        ic::SVector, 
        alg::NewtonLinear
    )

    ndim = dimension(ds)
    delta_x = Array{Float64}(undef, alg.iterations)

    # Upper and lower bounds for each variable
    min_arr, max_arr = nothing, nothing
    if !isnothing(alg.bounds)
        if "min" in keys(alg.bounds)
            min_b = alg.bounds["min"]
            min_arr = ones(length(ic)) * -Inf
            min_arr = construct_bounds(min_arr, min_b)

        end
        if "max" in keys(alg.bounds)
            max_b = alg.bounds["max"]
            max_arr = ones(length(ic)) * Inf64
            max_arr = construct_bounds(max_arr, max_b)
        end
    else
        max_arr = nothing
        min_arr = nothing
    end

    xs = Array{Float64}(undef, alg.iterations+1, length(ic))

    xs[1, :] = ic
    report = Array{Any}(undef, alg.iterations+1, 6)

    min_step = true
    i = 1
    prev_error = norm(F_x(ds, ic))
    next_error = prev_error

    # Create re-used variables
    f_rule = dynamic_rule(ds)
    s_x, lhs_mat, rhs_vec, f_x, f_s_x = _prealocate_variables(ndim)
    del_x = ic[end]

    while (i <= alg.iterations) & min_step & (prev_error * alg.solve_kwargs.error_flex >= next_error) & (del_x[end] < alg.max_period)
        del_x, dx, k = _iterate_problem(
            tds=tds,
            ds=ds,
            x_i=copy(xs[i, :]),
            ndim=ndim,
            s_x=s_x,
            lhs_mat=lhs_mat,
            rhs_vec=rhs_vec,
            f_x=f_x,
            f_s_x=f_s_x,
            f=f_rule,
            damping=damping,
            damping_α=alg.solve_kwargs.damping_α,
            damping_c=alg.solve_kwargs.damping_c,
            damping_ρ=alg.solve_kwargs.damping_ρ,
            damping_max_steps=alg.solve_kwargs.damping_max_steps,
            min_b=min_arr,
            max_b=max_arr,
            max_period=alg.solve_kwargs.max_period
        )

        xs[i+1, :] .= del_x
        delta_x[i] = dx
        
        prev_error = next_error
        next_error = norm(F_x(ds, del_x))
        
        report[i, :] = [i, del_x[end], dx, next_error, k]
        i += 1
        if dx < alg.solve_kwargs.min_norm
            min_step = false
        end
    end

    if alg.print_report
        end_row = max(i-2, 1)
        pretty_table(report[1:end_row, :], header=["Iteration", "Period", "Step Size", "Error", "# Line search"])
    end
    
    if (i - 1) < 1
        println("Iterations not successful. This can be because the error is larger in the next step, or the maximum period has been exceeded.")
    end
    return xs[max(i-1, 1), :]
end
