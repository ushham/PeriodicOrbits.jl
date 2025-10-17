using Test
using PeriodicOrbits
using LinearAlgebra: norm, I

@inbounds function lorenz63(u, p, t)
    σ, r, b = p
    du1 = σ * (u[2] - u[1])
    du2 = - u[1] * u[3] + r * u[1] - u[2]
    du3 = u[1] * u[2] - b * u[3]
    return SVector{3}(du1, du2, du3)
end

@inbounds function lorenz63_j(u, p, t)
    σ, r, b = p
    r1 = [-σ, σ, 0]
    r2 = [(r - u[3]), -1, -u[1]]
    r3 = [u[2], u[1], -b]
    return SMatrix{3, 3, Float64}(vcat(r1, r2, r3))
end

# @testset "Linear Newton method" begin
    
ig = InitialGuess(SVector(1.0, 2.0, 5.0), 4.2)
alg = NewtonLinear()
ds = CoupledODEs(lorenz63, [0.0, 10.0, 0.0], [10.0, 28.0, 8 / 3]; diffeq=(abstol=1e-11, reltol=1e-11))
tds = TangentDynamicalSystem(ds, J=lorenz63_j, Q0=SMatrix{3, 3}(1.0I))

res = periodic_orbit(tds, ds, alg, ig)



    @test !isnothing(res)
    if !isnothing(res)
        u0 = res.points[1]
        T = res.T
        reinit!(ds, u0)
        step!(ds, T, true)
        @test norm(current_state(ds) - u0) <= 1e-6
    end

    res = periodic_orbits(ds, alg, igs)
    @test length(res) == 2

    for po in res
        u0 = po.points[1]
        T = po.T
        reinit!(ds, u0)
        step!(ds, T, true)
        @test norm(current_state(ds) - u0) <= 1e-6
    end
end