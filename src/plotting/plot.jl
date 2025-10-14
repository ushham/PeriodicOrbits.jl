export plot, plot!

using Plots
import Plots: plot, plot!

"""
    Function that extends the function `plot` from `Plots`, to plot a UPO.
    # Arguments
    - `ds::CoupledODEs`: As in the `DynamicalSystems` library.
    - `po::PeriodicOrbit`: PO solution.
    - `axis::Union{Tuple{Int}}`: Projection axes of the UPO to plot.
    - `Δt::Float64`: Timestep for integration, defaults to `0.01`.

    # Returns
    `plot`

"""
function plot(
    ds::DynamicalSystem, 
    po::PeriodicOrbit; 
    axis::Union{Tuple{I, I}, Tuple{I, I, I}}=(1, 2),
    Δt::Float64=0.01,
    kwargs...
    ) where {I<:Integer}

    u0 = po.points[1]
    T = po.T
    traj, t = trajectory(ds, T, u0; Δt)

    # add first point to last point
    push!(traj, traj[1])

    if length(axis) == 3
        plot(traj[:, axis[1]], traj[:, axis[2]], traj[:, axis[3]], kwargs...)
    else
        plot(traj[:, axis[1]], traj[:, axis[2]], kwargs...)
    end
    return plot!()
end


"""
    Inplace function to extend the function `plot!` from `Plots`, to plot a UPO.
    # Arguments
    - `ls::CoupledODEs`: As in the `DynamicalSystems` library.
    - `po::PeriodicOrbit`: PO solution.
    - `axis::Union{Tuple{Int}}`: Projection axes of the UPO to plot.
    - `Δt::Float64`: Timestep for integration, defaults to `0.01`.

    # Returns
    `plot!`
"""
function plot!(
    ds::DynamicalSystem, 
    po::PeriodicOrbit; 
    axis::Union{Tuple{I, I}, Tuple{I, I, I}}=(1, 2),
    Δt::Float64=0.01,
    kwargs...
    )  where {I<:Integer}

    u0 = po.points[1]
    T = po.T
    traj, t = trajectory(ds, T, u0; Δt)

    # add first point to last point
    push!(traj, traj[1])

    if length(axis) == 3
        plot!(traj[:, axis[1]], traj[:, axis[2]], traj[:, axis[3]], kwargs...)
    else
        plot!(traj[:, axis[1]], traj[:, axis[2]], kwargs...)
    end
    return plot!()
end