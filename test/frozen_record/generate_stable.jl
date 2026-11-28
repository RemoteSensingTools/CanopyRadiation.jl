# Generator of test/frozen_record/reference_stable.toml: outputs of the donor solver
# that StableTwoStream ports, CanopyColumn's `canopy_two_stream_absorption!`
# (src/radiation/two_stream_absorption.jl, with `_canopy_layer_rates`), as IEEE-754
# bit patterns. NOT part of the test suite: it needs CanopyColumn, which the package
# does not depend on. Run once, deliberately, in an environment that has both
# packages, e.g.
#
#     julia --project=<env with CanopyColumn and CanopyRadiation> generate_stable.jl
#
# The reference must not be regenerated from CanopyRadiation code; regeneration is a
# deliberate, reviewed act, and the donor commit is recorded in [meta].
#
# The record depends on the execution target: without native FMA, Base's exp/expm1/sinh
# round differently (the donor moves with them). The committed record comes from a
# native-FMA target, and test/stable_responses.jl compares it only there. A record for
# a target without native FMA can be generated there into a separate file and added to
# the test.
#
# Every vector runs from the ground (index 1) to the canopy top, the donor's order.
# Optics, G and β are written per layer even where the donor received a scalar.

using CanopyColumn
using Random
using TOML

const CC = CanopyColumn
const OUT = joinpath(@__DIR__, "reference_stable.toml")
const NCASE = 36

hex(x::Float64) = "0x" * string(reinterpret(UInt64, x); base = 16, pad = 16)
hex(x::Float32) = "0x" * string(reinterpret(UInt32, x); base = 16, pad = 8)

function optics(rng, ::Type{FT}, k) where {FT}
    k == 1 && (ρ = FT(0.6rand(rng)); τ = FT(0.6rand(rng)); return ρ + τ > 1 ? (ρ, one(FT) - ρ) : (ρ, τ))
    k == 2 && (ρ = FT(rand(rng)); return (ρ, one(FT) - ρ))                       # conservative
    k == 3 && (ω = one(FT) - FT(rand(rng, 1:64)) * eps(FT); ρ = ω * FT(rand(rng)); return (ρ, ω - ρ))
    k == 4 && return (zero(FT), zero(FT))                                        # black leaf
    k == 5 && (ρ = FT(rand(rng)); return (ρ, one(FT) - ρ + FT(rand(rng, 0:8)) * eps(FT)))
    return (FT(0.1rand(rng)), FT(0.1rand(rng)))                                  # dark PAR leaf
end

function case(rng, ::Type{FT}, j) where {FT}
    n = rand(rng, 1:12)
    ok = mod1(j, 6)
    layer_optics = isodd(j ÷ 6) ? [optics(rng, FT, rand(rng) < 0.7 ? ok : rand(rng, 1:6)) for _ in 1:n] :
                   fill(optics(rng, FT, ok), n)
    G = iseven(j) ? [FT(rand(rng)) for _ in 1:n] : fill(FT(0.5), n)
    β = j % 3 == 0 ? [FT(rand(rng)) for _ in 1:n] : fill(FT(rand(rng)), n)
    mk = mod1(j, 5)
    μ = mk == 1 ? zero(FT) : mk == 2 ? one(FT) : mk == 3 ? FT(1e-3) : FT(0.05 + 0.95rand(rng))
    pk = mod1(j ÷ 2, 4)
    pai = [pk == 1 ? FT(10.0^(-10 + 8rand(rng))) :
           pk == 2 ? (rand(rng) < 0.3 ? zero(FT) : FT(0.02 + 1.48rand(rng))) :
           pk == 3 ? FT(0.02 + 1.48rand(rng)) : FT(1.5 + 6.5rand(rng)) for _ in 1:n]
    j == 7 && (pai .= zero(FT))
    αd, αf = FT(rand(rng)), FT(rand(rng))
    j % 9 == 0 && (αd = one(FT); αf = zero(FT))
    return (; n, ρ = first.(layer_optics), τ = last.(layer_optics), G, β, μ, pai, αd, αf)
end

function generate()
    ref = Dict{String,Any}()
    commit = strip(read(`git -C $(pkgdir(CC)) rev-parse --short HEAD`, String))
    dirty = !isempty(strip(read(`git -C $(pkgdir(CC)) status --porcelain src/radiation`, String)))
    ref["meta"] = Dict(
        "donor" => "CanopyColumn.canopy_two_stream_absorption! (src/radiation/two_stream_absorption.jl)",
        "donor_commit" => commit,
        "donor_radiation_source_modified" => dirty,
        "generated_with_julia" => string(VERSION),
        "precisions" => ["Float32", "Float64"],
        "cases" => NCASE,
        "order" => "ground to top (index 1 = lowest layer / ground interface)",
    )
    for (FT, seed) in ((Float32, 0x32), (Float64, 0x64))
        rng = Xoshiro(seed)
        for j in 1:NCASE
            c = case(rng, FT, j)
            dir = zeros(FT, c.n); dif = zeros(FT, c.n)
            ws = CC.TwoStreamAbsorptionWorkspace(FT, c.n)
            out = CC.canopy_two_stream_absorption!(dir, dif, ws, c.ρ, c.τ, c.pai, c.G, c.β, c.μ, c.αd, c.αf)
            coeff = ws.coefficients   # (u, d, beam, r, t, a_dir, a_dif) per layer
            ref["$FT/case$(lpad(j, 2, '0'))"] = Dict(
                "rho" => hex.(c.ρ), "tau" => hex.(c.τ), "G" => hex.(c.G), "beta" => hex.(c.β),
                "pai" => hex.(c.pai), "mu" => hex(c.μ),
                "albedo_direct" => hex(c.αd), "albedo_diffuse" => hex(c.αf),
                "direct" => hex.(dir), "diffuse" => hex.(dif),
                "ground_direct" => hex(out.ground_direct), "ground_diffuse" => hex(out.ground_diffuse),
                "reflected_direct" => hex(out.reflected_direct), "reflected_diffuse" => hex(out.reflected_diffuse),
                "beam_up" => hex.(getindex.(coeff, 1)), "beam_down" => hex.(getindex.(coeff, 2)),
                "beam_transmission" => hex.(getindex.(coeff, 3)), "reflection" => hex.(getindex.(coeff, 4)),
                "transmission" => hex.(getindex.(coeff, 5)), "direct_absorptance" => hex.(getindex.(coeff, 6)),
                "diffuse_absorptance" => hex.(getindex.(coeff, 7)),
            )
        end
    end
    open(OUT, "w") do io
        println(io, "# Donor outputs for the StableTwoStream port (CanopyRadiation 0.3.0), produced by")
        println(io, "# test/frozen_record/generate_stable.jl from CanopyColumn's canopy_two_stream_absorption!.")
        println(io, "# Values are IEEE-754 bit patterns (hex). Vectors run ground to top. DO NOT regenerate")
        println(io, "# from CanopyRadiation code; regeneration is a deliberate, reviewed act.")
        println(io, "# Generated on an x86-64 target with native FMA; test/stable_responses.jl compares it only")
        println(io, "# on such targets (FrozenRecord.native_fma()) and skips it elsewhere. A record for a")
        println(io, "# target without native FMA can be added by running generate_stable.jl there.")
        TOML.print(io, ref; sorted = true)
    end
    return OUT
end

generate()
