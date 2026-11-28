# StableTwoStream, LayerResponse, pifm_canopy_rates, the sixth CanopyRates field and
# solve_column_responses! (CanopyRadiation 0.3.0): bit identity with the frozen donor
# record (CanopyColumn's canopy_two_stream_absorption!, test/frozen_record/
# reference_stable.toml), energy closure, physical limits and invariants, records,
# inference, allocations, ForwardDiff and input validation.
#
# The donor record was generated on a target with native fused multiply-add. On such
# targets (FrozenRecord.native_fma()) it is compared bit for bit. On other targets
# Base's exp/expm1/sinh round differently and no record exists for them, so that one
# comparison is skipped (@test_skip, with an @info naming the reason); a record for
# such a target can be added by running test/frozen_record/generate_stable.jl there.
# Every other test in this file has its own tolerance and runs on every target.

using CanopyOptics
using CanopyRadiation
using ForwardDiff
using Test
using TOML

include("forwarddiff_hooks.jl")
isdefined(@__MODULE__, :FrozenRecord) || include(joinpath(@__DIR__, "frozen_record", "compute.jl"))

const REFERENCE_STABLE_PATH = joinpath(@__DIR__, "frozen_record", "reference_stable.toml")

stable_hex(::Type{Float64}, s::AbstractString) = reinterpret(Float64, parse(UInt64, s))
stable_hex(::Type{Float32}, s::AbstractString) = reinterpret(Float32, parse(UInt32, s))
stable_hex(::Type{FT}, v::AbstractVector) where {FT} = FT[stable_hex(FT, s) for s in v]
reversed(x) = view(x, reverse(eachindex(x)))

# Small deterministic generator (SplitMix64), so the test needs no Random dependency.
mutable struct SplitMix
    state::UInt64
end
function next_bits!(g::SplitMix)
    g.state += 0x9e3779b97f4a7c15
    z = g.state
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end
unif(g::SplitMix) = (next_bits!(g) >> 11) * 0x1.0p-53     # [0, 1)
upto(g::SplitMix, n::Int) = 1 + Int(next_bits!(g) % UInt64(n))  # 1:n

# Number of halvings StableTwoStream applies to a layer (the loop of `_layer_response`).
function stable_doublings(m::StableTwoStream, r::CanopyRates, area)
    FT = typeof(area)
    a = r.absorption + r.backscatter
    h, d = area, 0
    while h * max(a + r.backscatter, r.extinction) > m.thin_norm
        h /= FT(2)
        d += 1
    end
    return d
end

close_to(x, ref, rtol, ::Type{FT}) where {FT} =
    isfinite(x) && abs(big(x) - ref) <= rtol * abs(ref) + floatmin(FT)

bigrates(r::CanopyRates) = CanopyRates(map(f -> big(getfield(r, f)), fieldnames(CanopyRates))...)

# Exact (BigFloat) AnalyticTwoStream numbers of a layer with the same rates. The direct
# absorptance of AnalyticTwoStream is 1 - u - d - T_beam, which uses k - (s_b + s_f)
# for the absorbed share of the intercepted beam; StableTwoStream uses
# k · beam_absorptance. The difference of the rounded rates (the beam-partition defect,
# a few eps) is added back exactly: A_dir = 1 - u - d - T_beam + defect · (1 - T_beam).
function analytic_response(r::CanopyRates, area)
    rb = bigrates(r)
    op = layer_operator(AnalyticTwoStream(), rb, big(area))
    defect = iszero(rb.extinction) ? BigFloat(0) :
        rb.beam_absorptance - (1 - (rb.beam_up + rb.beam_down) / rb.extinction)
    return (; reflection = op.reflection, transmission = op.transmission, beam_up = op.beam_up,
        beam_down = op.beam_down, beam_transmission = op.beam_transmission,
        direct_absorptance = iszero(rb.extinction) ? BigFloat(0) :
            1 - op.beam_up - op.beam_down - op.beam_transmission + defect * (1 - op.beam_transmission),
        diffuse_absorptance = 1 - op.reflection - op.transmission, operator = op, defect)
end

const RESPONSE_FIELDS = (:reflection, :transmission, :beam_up, :beam_down, :beam_transmission,
    :direct_absorptance, :diffuse_absorptance)

# ---------------------------------------------------------------------------
# Rounding budgets for comparisons with exact (BigFloat) values: first-order forward
# error bounds, field by field, derived before the comparisons were run.
#
# Sub-slab (relative, from operation counts): r, t, a_dif ≤ 8 eps (at most 16 rounded
# operations, including at most 3 libm calls of at most 1 ulp, on nonnegative
# quantities; no subtraction of nearly equal numbers); u, d, a_dir ≤ 16 eps (the same
# plus the source series, whose summed magnitudes are at most e^thin_norm ≤ e times its
# first term); T_beam ≤ 1 eps (one libm call).
#
# Doubling: every new number is a sum of nonnegative terms, each a product/quotient of
# the old numbers, the escape e = t + a_dif and the denominator e (1 + r):
#     r' = r + t² r/den,  t' = t²/den,  a' = a + a t/e,
#     u' = u + t r d/den + t u b/den,  d' = d b + t d/den + t r u b/den,
#     a_dir' = a_dir + a_dir b + a d/e + a u b/e,  b' = b².
# Linearising, the relative error of each new number is Σ_j c_j δ_j, where c_j is the
# term-weighted exponent of old number j, with δ(ln e) = (t δ_t + a δ_a)/e and
# δ(ln(1 + r)) = r δ_r/(1 + r) expanded (so t' ≈ t/(1 + r) for a ≪ t keeps δ_t, it
# does not double it; b' = b² doubles δ_b). Bounding |Σ c_j δ_j| ≤ Σ |c_j| δ_j and
# adding the rounding of the step (≤ 8 operations, 4 eps, for r, t, a_dif; ≤ 10, 5 eps,
# for u, d, a_dir; 1/2 eps for b²) gives the budget after each doubling. The weights
# are evaluated at the exact (BigFloat AnalyticTwoStream) numbers of each level's
# slab. So the 2^d amplification applies to T_beam (and to t only where a_dif ≫ t), not
# to every field.
#
# Column sweep: each layer's numbers enter an output through the downward and the
# upward pass (at most twice), plus at most 12 rounded operations per layer (6 eps).
# The one subtraction, 1 - R_below, is kept away from cancellation by using albedos and
# layer reflectances ≤ 1/2 wherever the comparison is relative:
#     column_rtol = Σ_layers (2 · max_field budget + 6 eps).
#
# Numbers below floatmin(FT) have no relative accuracy (gradual underflow), so every
# comparison also allows an absolute floatmin(FT).
# ---------------------------------------------------------------------------
function layer_budgets(m::StableTwoStream, r::CanopyRates, L)
    FT = typeof(L)
    E = Float64(eps(FT))
    d = stable_doublings(m, r, L)
    δ = [8E, 8E, 8E, 16E, 16E, 16E, E]              # r, t, a_dif, u, d, a_dir, T_beam
    step = [4E, 4E, 4E, 5E, 5E, 5E, E / 2]
    unit(i) = (x = zeros(BigFloat, 7); x[i] = 1; x)
    h = big(L) / big(2)^d
    for k in 0:(d - 1)
        v = analytic_response(r, h * big(2)^k)
        R, T, A, U, Dn, AD, B = v.reflection, v.transmission, v.diffuse_absorptance, v.beam_up,
            v.beam_down, v.direct_absorptance, v.beam_transmission
        e = T + A
        de = [0, T / e, A / e, 0, 0, 0, 0]          # δ ln e
        dden = de .+ [R / (1 + R), 0, 0, 0, 0, 0, 0] # δ ln den
        den = e * (1 + R)
        rows = (
            [(R, unit(1)), (T * T * R / den, 2unit(2) + unit(1) - dden)],
            [(T * T / den, 2unit(2) - dden)],
            [(A, unit(3)), (A * T / e, unit(3) + unit(2) - de)],
            [(U, unit(4)), (T * R * Dn / den, unit(2) + unit(1) + unit(5) - dden),
             (T * U * B / den, unit(2) + unit(4) + unit(7) - dden)],
            [(Dn * B, unit(5) + unit(7)), (T * Dn / den, unit(2) + unit(5) - dden),
             (T * R * U * B / den, unit(2) + unit(1) + unit(4) + unit(7) - dden)],
            [(AD, unit(6)), (AD * B, unit(6) + unit(7)), (A * Dn / e, unit(3) + unit(5) - de),
             (A * U * B / e, unit(3) + unit(4) + unit(7) - de)],
            [(B * B, 2unit(7))],
        )
        δ = map(1:7) do i
            total = sum(first, rows[i])
            iszero(total) && return step[i]           # an exact zero stays zero
            c = sum(w / total * p for (w, p) in rows[i])
            Float64(sum(abs.(c) .* δ)) + step[i]
        end
    end
    return (; reflection = δ[1], transmission = δ[2], diffuse_absorptance = δ[3], beam_up = δ[4],
        beam_down = δ[5], direct_absorptance = δ[6], beam_transmission = δ[7])
end
column_rtol(::Type{FT}, budgets) where {FT} =
    sum(b -> 2 * maximum(values(b)) + 6 * eps(FT), budgets; init = 0.0)
budgets_of(m, rates, areas) = [layer_budgets(m, r, a) for (r, a) in zip(rates, areas)]

# Energy-closure bounds (derived; in eps(FT), first order in rounding):
#
# Diffuse: R + T + A_dif = 1 holds for the sub-slab formulas in exact arithmetic; each
# of the three numbers carries at most 12 u (6 eps) of rounding (at most 3 libm calls of
# at most 1 ulp and 6 rounded operations), so the sub-slab defect is at most 6 eps.
# A doubling maps the sum exactly onto itself, r' + t' + a' = r + t + a (because
# escape = t + a_dif), and adds at most 8 u (4 eps) of rounding. Hence
#     |R + T + A_dif - 1| ≤ (6 + 4d) eps.
# Direct: a doubling maps the defect S - 1 of u + d + T_beam + A_dir onto
# (S - 1)(1 + T_k), T_k the transmission of the slab being doubled (exact algebra of
# the doubling formulas), and adds at most 10 u (5 eps); the sub-slab defect is at most
# 8 eps (libm in exp(-kh) and expm1(-kh), the source series with summed magnitudes
# ≤ e^thin_norm times its first term). Hence, with A = Π_k (1 + T_k) =
# (1 - T_beam)/(1 - T_sub) (= 2^d for k = 0),
#     |u + d + T_beam + A_dir - 1| ≤ (8 + 5d) A eps.
# A approaches 2^d when the diffuse rates set the halving and k is small (G_dir ≪ G_hemi).
# Column (an estimate, first order): each layer's defect enters weighted by the flux
# entering it, the unscattered beam B_i at its top for the direct defect and the
# diffuse fluxes D_i (from above) + U_(i+1) (from below) for the diffuse defect, plus at
# most 12 rounded operations per layer in the sweep, each relative to those fluxes:
#     |column sum - 1| ≤ Σ_i [B_i e_dir,i + (D_i + U_(i+1)) (e_dif,i + 6)] eps.
# The fluxes come from solve_column on the same operators with the larger of the two
# ground albedos (every flux grows with the albedo). They are not bounded by 2: a
# nearly reflecting layer over bright ground traps diffuse light between them
# (amplification 1/(1 - R · albedo)), which the weights carry.
function closure_bounds(m::StableTwoStream, r::CanopyRates, area)
    d = stable_doublings(m, r, area)
    h = area / 2^d
    A = iszero(r.extinction) ? 2.0^d :
        Float64((1 - exp(-big(r.extinction) * big(area))) / (1 - exp(-big(r.extinction) * big(h))))
    return (; diffuse = 6 + 4d, direct = (8 + 5d) * max(A, 1.0))
end

# Column closure defects (in eps) and their flux-weighted bounds for unit direct and
# unit diffuse irradiance.
function column_closure(m::StableTwoStream, rates, areas, layers, s_dir, s_dif)
    FT = eltype(first(layers))
    n = length(layers)
    sol = solve_column_responses!(ColumnResponseWorkspace(FT, n), layers, s_dir, s_dif, true)
    ops = LayerOperator.(layers)
    soil = max(s_dir, s_dif)
    fd = solve_column(ops, one(FT), zero(FT), soil)
    ff = solve_column(ops, zero(FT), one(FT), soil)
    bound_dir = bound_dif = 0.0
    for i in 1:n
        b = closure_bounds(m, rates[i], areas[i])
        bound_dir += fd.direct[i] * b.direct + (fd.down[i] + fd.up[i + 1]) * (b.diffuse + 6)
        bound_dif += (ff.down[i] + ff.up[i + 1]) * (b.diffuse + 6)
    end
    e_dir = Float64(abs(sum(big, sol.direct_absorption) + big(sol.ground_direct) + big(sol.reflected_direct) - 1) / eps(FT))
    e_dif = Float64(abs(sum(big, sol.diffuse_absorption) + big(sol.ground_diffuse) + big(sol.reflected_diffuse) - 1) / eps(FT))
    weight = maximum(i -> max(fd.down[i] + fd.up[i + 1], ff.down[i] + ff.up[i + 1]), 1:n)
    return (; sol, e_dir, e_dif, bound_dir, bound_dif, weight)
end


@testset "StableTwoStream: frozen donor record (CanopyColumn $(TOML.parsefile(REFERENCE_STABLE_PATH)["meta"]["donor_commit"])), bit for bit" begin
    ref = TOML.parsefile(REFERENCE_STABLE_PATH)
    @test ref["meta"]["donor_radiation_source_modified"] === false
    if !FrozenRecord.native_fma()
        @info "StableTwoStream donor record skipped: the donor record was generated on a " *
              "native-FMA target; no record exists for this target"
        @test_skip "StableTwoStream donor record (native-FMA target only)"
    else
        checked = 0
        for pname in ref["meta"]["precisions"], j in 1:ref["meta"]["cases"]
            FT = pname == "Float32" ? Float32 : Float64
            c = ref["$pname/case$(lpad(j, 2, '0'))"]
            val(k) = stable_hex(FT, c[k])
            ρ, τ, G, β, pai = val("rho"), val("tau"), val("G"), val("beta"), val("pai")
            μ, ad, af = val("mu"), val("albedo_direct"), val("albedo_diffuse")
            n = length(pai)
            m = StableTwoStream(FT)
            # Ground-to-top order of the record, through reversed views.
            resp = [layer_response(m, pifm_canopy_rates(ρ[i], τ[i], G[i], β[i], μ), pai[i]) for i in 1:n]
            dir, dif = zeros(FT, n), zeros(FT, n)
            ws = ColumnResponseWorkspace(reversed(dir), reversed(dif), reversed(zeros(FT, n + 1)),
                reversed(zeros(FT, n + 1)), reversed(zeros(FT, n + 1)))
            sol = solve_column_responses!(ws, reversed(resp), ad, af, !iszero(μ))
            # The package's own top-to-bottom order.
            ws2 = ColumnResponseWorkspace(FT, n)
            sol2 = solve_column_responses!(ws2, reverse(resp), ad, af, !iszero(μ))
            same(x, y) = (checked += 1; x === y)
            @test all(same.(dir, val("direct")))
            @test all(same.(dif, val("diffuse")))
            @test all(same.(reverse(sol2.direct_absorption), val("direct")))
            @test all(same.(reverse(sol2.diffuse_absorption), val("diffuse")))
            for k in ("ground_direct", "ground_diffuse", "reflected_direct", "reflected_diffuse")
                @test same(getfield(sol, Symbol(k)), val(k))
                @test same(getfield(sol2, Symbol(k)), val(k))
            end
            for k in RESPONSE_FIELDS
                @test all(same.(getfield.(resp, k), val(string(k))))
            end
        end
        # Per case: two absorptance vectors and four scalars on two paths, seven numbers per layer.
        @test checked == sum(2 * (2 * length(c["pai"]) + 4) + 7 * length(c["pai"])
                             for (k, c) in ref if k != "meta")
    end
end

@testset "CanopyRates beam_absorptance (sixth field)" begin
    for FT in (Float32, Float64)
        # Five-argument constructor: max(0, k - (s_b + s_f)) / k, zero for k = 0.
        r5 = CanopyRates(FT(0.12), FT(0.08), FT(0.05), FT(0.06), FT(0.7))
        @test r5.beam_absorptance === (FT(0.7) - (FT(0.05) + FT(0.06))) / FT(0.7)
        @test CanopyRates(FT(0.12), FT(0.08), FT(0.05), FT(0.06), zero(FT)).beam_absorptance === zero(FT)
        @test CanopyRates(FT(0.12), FT(0.08), FT(0.5), FT(0.6), FT(1)).beam_absorptance === zero(FT)
        @test CanopyRates{FT}(FT(0.12), FT(0.08), FT(0.05), FT(0.06), FT(0.7)) === r5
        r6 = CanopyRates(FT(0.12), FT(0.08), FT(0.05), FT(0.06), FT(0.7), FT(0.3))
        @test r6.beam_absorptance === FT(0.3)
        @test convert(CanopyRates{FT}, r5) === r5
        # Plain to dual keeps an explicit sixth field (not the value implied by five rates).
        D = ForwardDiff.Dual{Nothing,FT,1}
        rd = convert(CanopyRates{D}, r6)
        @test rd isa CanopyRates{D}
        @test ForwardDiff.value(rd.beam_absorptance) === FT(0.3)
        @test iszero(ForwardDiff.partials(rd.beam_absorptance)[1])
        @test ForwardDiff.value(rd.extinction) === FT(0.7)
        # 4SAIL fills it with 1 - (R + T); clumping scales the rates, not the absorptance.
        geom = FourSAILGeometry(spherical_leaves(); sza_deg = FT(30), vza_deg = zero(FT), raa_deg = zero(FT))
        r4 = foursail_canopy_rates(geom, FT(0.45), FT(0.43))
        @test r4.beam_absorptance === one(FT) - (FT(0.45) + FT(0.43)) === r4.absorption
        rc = foursail_canopy_rates(geom, FT(0.45), FT(0.43), FT(0.7))
        @test rc.beam_absorptance === r4.beam_absorptance
        @test rc.extinction === FT(0.7) * r4.extinction
        # Conservative leaves: exactly zero, where k - (s_b + s_f) can be negative.
        @test foursail_canopy_rates(geom, FT(0.6), one(FT) - FT(0.6)).beam_absorptance >= 0
        @test pifm_canopy_rates(FT(0.3), one(FT) - FT(0.3), FT(0.5), FT(0.37), FT(0.41)).beam_absorptance === zero(FT)
    end
    @test_throws ArgumentError CanopyRates(0.1, 0.2, 0.05, 0.05, 0.5, 0.5f0)
    @test_throws ArgumentError CanopyRates{Int}(1, 1, 1, 1, 1, 1)
    @test isbitstype(CanopyRates{Float32}) && isbitstype(CanopyRates{Float64})
end

@testset "pifm_canopy_rates and PIFMClosure" begin
    for FT in (Float32, Float64)
        ρ, τ, G, β, μ = FT(0.1), FT(0.05), FT(0.5), FT(0.6), FT(0.8)
        r = pifm_canopy_rates(ρ, τ, G, β, μ)
        @test r === pifm_canopy_rates(ρ, τ, G, G, β, μ)
        @test r === pifm_canopy_rates(PIFMClosure(FT), ρ, τ, G, β, μ)
        # Four parameters; the coefficients of the donor follow exactly from D = 2, β₀ = 3/8.
        c = PIFMClosure(FT)
        @test (c.diffusivity, c.isotropic_backscatter_fraction, c.scattering_floor, c.optics_roundoff) ===
              (FT(2), FT(0.375), eps(FT), 16 * eps(FT))
        @test CanopyRadiation._pifm_backscatter_coefficients(c) ===
              (; intercept = FT(2), slope = FT(0.5), max_ratio = FT(1.5), isotropic_ratio = FT(0.75))
        # The default closure is the PIFM mapping with its literal coefficients (bits).
        rng = SplitMix(7)
        for _ in 1:2000
            ρx = FT(unif(rng)); τx = unif(rng) < 0.3 ? one(FT) - ρx : FT(unif(rng)) * (one(FT) - ρx)
            Gx, βx, μx = FT(unif(rng)), FT(unif(rng)), unif(rng) < 0.1 ? zero(FT) : FT(unif(rng))
            ω = min(one(FT), ρx + τx)
            α = one(FT) - ω
            back = ω > eps(FT) ? min(FT(1.5) * ω, (ρx / ω) * (FT(2) - ω / FT(2))) : FT(0.75) * ω
            K = iszero(μx) ? zero(FT) : Gx / μx
            lit = CanopyRates(FT(2) * Gx * α, Gx * back, ω * βx * K, ω * (one(FT) - βx) * K, K, α)
            @test pifm_canopy_rates(ρx, τx, Gx, βx, μx) === lit
        end
        # G_hemi sets the diffuse rates, G_dir the beam.
        r2 = pifm_canopy_rates(ρ, τ, FT(0.3), FT(0.5), β, μ)
        @test (r2.absorption, r2.backscatter) === (r.absorption, r.backscatter)
        @test r2.extinction === FT(0.3) / μ
        # Horizon: no beam rates, diffuse rates unchanged.
        r0 = pifm_canopy_rates(ρ, τ, G, β, zero(FT))
        @test (r0.extinction, r0.beam_up, r0.beam_down) === (zero(FT), zero(FT), zero(FT))
        @test (r0.absorption, r0.backscatter, r0.beam_absorptance) === (r.absorption, r.backscatter, r.beam_absorptance)
        # The diffusivity scales every diffuse rate (absorption and backscatter alike);
        # each rate is a product of at most four rounded operations in D (tolerance 4 eps).
        r166 = pifm_canopy_rates(PIFMClosure(FT; diffusivity = FT(1.66)), ρ, τ, G, β, μ)
        @test isapprox(r166.absorption, FT(0.83) * r.absorption; rtol = 4eps(FT))
        @test isapprox(r166.backscatter, FT(0.83) * r.backscatter; rtol = 4eps(FT))
        @test (r166.extinction, r166.beam_up, r166.beam_down, r166.beam_absorptance) ===
              (r.extinction, r.beam_up, r.beam_down, r.beam_absorptance)
        # Grey longwave (Elsasser): D = 1.66, β₀ = 1/2; a leaf without longwave
        # transmission has rates 1.66 G ε and 1.66 G ρ (≤ 4 rounded operations each).
        lw = PIFMClosure(FT; diffusivity = FT(1.66), isotropic_backscatter_fraction = FT(0.5))
        for ρlw in (FT(0.02), FT(0.05), FT(0.1))
            rl = pifm_canopy_rates(lw, ρlw, zero(FT), FT(0.6), FT(0.5), FT(0.7))
            @test isapprox(rl.absorption, FT(1.66) * FT(0.6) * (one(FT) - ρlw); rtol = 4eps(FT))
            @test isapprox(rl.backscatter, FT(1.66) * FT(0.6) * ρlw; rtol = 4eps(FT))
        end
        # Backscatter is never negative and never more than the scattered diffuse light
        # (D ω G), for any admissible closure.
        rng = SplitMix(11)
        for _ in 1:2000
            cx = PIFMClosure(FT; diffusivity = FT(1 + 3unif(rng)), isotropic_backscatter_fraction = FT(0.5unif(rng)))
            ρx = FT(unif(rng)); τx = FT(unif(rng)) * (one(FT) - ρx)
            rx = pifm_canopy_rates(cx, ρx, τx, FT(0.5), FT(0.5), FT(0.5))
            ωx = ρx + τx
            @test zero(FT) <= rx.backscatter <= cx.diffusivity * FT(0.5) * ωx * (1 + 4eps(FT))
        end
        # Within roundoff above 1 is accepted and capped.
        @test pifm_canopy_rates(FT(0.5), FT(0.5) + 8eps(FT), G, β, μ).beam_absorptance === zero(FT)
        # Broadcasting over arrays.
        rv = pifm_canopy_rates.(FT[0.1, 0.2], FT[0.05, 0.1], G, β, μ)
        @test rv == [pifm_canopy_rates(FT(0.1), FT(0.05), G, β, μ), pifm_canopy_rates(FT(0.2), FT(0.1), G, β, μ)]
        @test isbitstype(PIFMClosure{FT})
        @test (@inferred pifm_canopy_rates(ρ, τ, G, β, μ)) isa CanopyRates{FT}
        @test (@inferred pifm_canopy_rates(ρ, τ, G, G, β, μ)) isa CanopyRates{FT}
        @test (@inferred PIFMClosure(FT)) isa PIFMClosure{FT}
        Dl = ForwardDiff.Dual{Nothing,FT,1}
        cl = PIFMClosure(FT; diffusivity = ForwardDiff.Dual{Nothing}(FT(2), one(FT)))
        @test (@inferred pifm_canopy_rates(cl, ρ, τ, G, β, μ)) isa CanopyRates{Dl}
        alloc_pifm(a, b, g, be, mu) = @allocated pifm_canopy_rates(a, b, g, be, mu)
        alloc_pifm(ρ, τ, G, β, μ)
        @test alloc_pifm(ρ, τ, G, β, μ) == 0
    end
    # Validation (ArgumentError), as in the donor.
    for args in ((-0.1, 0.1, 0.5, 0.5, 0.5), (0.6, 0.5, 0.5, 0.5, 0.5), (0.1, 0.1, 1.5, 0.5, 0.5),
                 (0.1, 0.1, 0.5, -0.1, 0.5), (0.1, 0.1, 0.5, 0.5, 1.5), (0.1, NaN, 0.5, 0.5, 0.5),
                 (0.1, 0.1, 0.5, 0.5, 1e-320))
        @test_throws ArgumentError pifm_canopy_rates(args...)
    end
    @test_throws ArgumentError pifm_canopy_rates(0.1, 0.1, 0.5, 0.5, 0.5f0)
    @test_throws ArgumentError pifm_canopy_rates(PIFMClosure(Float32), 0.1, 0.1, 0.5, 0.5, 0.5)
    # Closure parameters: D in [1, 4], β₀ in [0, 1/2], floor and roundoff ≥ 0, all finite.
    @test PIFMClosure(; diffusivity = 1.0).diffusivity === 1.0
    @test PIFMClosure(; diffusivity = 4.0).diffusivity === 4.0
    for kw in ((; diffusivity = 0.0), (; diffusivity = -1.0), (; diffusivity = Inf),
               (; diffusivity = 0.5), (; diffusivity = nextfloat(4.0)), (; diffusivity = 1e160),
               (; isotropic_backscatter_fraction = 0.6), (; isotropic_backscatter_fraction = -0.1),
               (; isotropic_backscatter_fraction = NaN), (; scattering_floor = NaN),
               (; scattering_floor = -1.0), (; optics_roundoff = -1.0))
        @test_throws ArgumentError PIFMClosure(; kw...)
    end
    @test PIFMClosure(; isotropic_backscatter_fraction = 0.5).isotropic_backscatter_fraction === 0.5
    @test PIFMClosure(; isotropic_backscatter_fraction = 0.0).isotropic_backscatter_fraction === 0.0
    @test_throws ArgumentError PIFMClosure{Float64}(2.0, 0.6, eps(), 16eps())
    @test_throws ArgumentError PIFMClosure(Float32; diffusivity = 2.0)
    # The seven coefficients of 0.3.0-DEV are no longer accepted one by one.
    @test_throws MethodError PIFMClosure(; absorption_factor = 1.66)
    @test_throws MethodError PIFMClosure(; backscatter_slope = 3.0)
end

@testset "StableTwoStream records, controls, layer_operator and validation" begin
    for FT in (Float32, Float64)
        m = StableTwoStream(FT)
        @test (m.thin_norm, m.series_terms, m.series_tolerance, m.dual_series_limit) ===
              (FT(0.5), precision(FT), eps(FT), sqrt(sqrt(eps(FT))))
        @test m === StableTwoStream(FT(0.5), precision(FT), eps(FT), sqrt(sqrt(eps(FT))))
        @test isbitstype(typeof(m)) && isbitstype(LayerResponse{FT}) && eltype(m) === FT
        r = pifm_canopy_rates(FT(0.1), FT(0.05), FT(0.5), FT(0.6), FT(0.8))
        z, o = zero(FT), one(FT)
        @test layer_response(m, r, z) === LayerResponse(z, o, z, z, o, z, z)
        resp = layer_response(m, r, FT(1.2))
        op = LayerOperator(resp)
        @test layer_operator(m, r, FT(1.2)) === op
        # A StableTwoStream operator works with solve_column! and interior_flux.
        sol = solve_column([op, layer_operator(m, r, FT(0.4))], FT(0.7), FT(0.3), FT(0.15))
        @test isapprox(sol.up[1] + sum(sol.absorption) + sol.ground, one(FT); rtol = 10eps(FT))
        @test interior_flux(m, r, FT(1.2), FT(0.6), FT(0.8), FT(0.1), FT(0.7)).down > 0
        # Zero extinction (G_dir = 0, or the μ = 0 sentinel, which must be paired with
        # has_beam = false): the beam passes, no direct absorptance.
        r0 = pifm_canopy_rates(FT(0.1), FT(0.05), FT(0.5), FT(0.6), z)
        resp0 = layer_response(m, r0, FT(2))
        @test resp0.beam_transmission === o && resp0.direct_absorptance === z
        # Validation
        @test_throws ArgumentError layer_response(m, r, -o)
        @test_throws ArgumentError layer_response(m, r, FT(Inf))
        @test_throws ArgumentError layer_response(m, r, FT(NaN))
        @test_throws ArgumentError layer_operator(m, r, FT(Inf))
        # Controls: thin_norm in (0, 1]; series_terms completing the series to eps;
        # series_tolerance in [0, eps]; dual_series_limit ≤ q_max (q^9/18! ≤ eps).
        @test_throws ArgumentError StableTwoStream(FT; thin_norm = z)
        @test_throws ArgumentError StableTwoStream(FT; thin_norm = FT(200))
        # Lower bound eps^(1/4): below eps/2 a sub-slab transmission rounds to one (review
        # case: eps/4, black layer of unit extinction and area, gave T_beam = 1 and
        # A_dir = 1).
        tmin = CanopyRadiation._min_thin_norm(FT)
        @test isapprox(tmin, eps(FT)^(1 // 4); rtol = eps(FT))
        @test StableTwoStream(FT; thin_norm = tmin).thin_norm === tmin
        @test_throws ArgumentError StableTwoStream(FT; thin_norm = prevfloat(tmin))
        @test_throws ArgumentError StableTwoStream(FT; thin_norm = eps(FT) / 4)
        black = CanopyRates(o, z, z, z, o, o)
        lb = layer_response(StableTwoStream(FT; thin_norm = tmin), black, o)
        bb = layer_budgets(StableTwoStream(FT; thin_norm = tmin), black, o)
        @test close_to(lb.beam_transmission, exp(-big(1)), bb.beam_transmission, FT)
        @test close_to(lb.direct_absorptance, -expm1(-big(1)), bb.direct_absorptance, FT)
        @test Float64(abs(big(lb.beam_transmission) + big(lb.direct_absorptance) - 1) / eps(FT)) <=
              closure_bounds(StableTwoStream(FT; thin_norm = tmin), black, o).direct
        @test_throws ArgumentError StableTwoStream(FT; thin_norm = nextfloat(o))
        @test StableTwoStream(FT; thin_norm = o).thin_norm === o
        @test_throws ArgumentError StableTwoStream(FT; series_terms = 0)
        @test_throws ArgumentError StableTwoStream(FT; series_terms = big(typemax(Int)) + 1)
        @test_throws ArgumentError StableTwoStream(FT; series_terms = -big(2)^70)
        # A huge admissible count is accepted without work proportional to it.
        @test StableTwoStream(FT; series_terms = typemax(Int)).series_terms == typemax(Int)
        @test (@elapsed StableTwoStream(FT; series_terms = typemax(Int))) < 1
        nmin = FT === Float32 ? 8 : 15                     # at thin_norm = 0.5
        @test StableTwoStream(FT; series_terms = nmin).series_terms == nmin
        @test_throws ArgumentError StableTwoStream(FT; series_terms = nmin - 1)
        @test_throws ArgumentError StableTwoStream(FT; thin_norm = o, series_terms = nmin)
        @test StableTwoStream(FT; series_tolerance = z).series_tolerance === z
        @test_throws ArgumentError StableTwoStream(FT; series_tolerance = -o)
        @test_throws ArgumentError StableTwoStream(FT; series_tolerance = 2eps(FT))
        @test_throws ArgumentError StableTwoStream(FT; dual_series_limit = FT(NaN))
        qmax_inside, qmax_outside = FT === Float32 ? (FT(9.6), FT(9.8)) : (FT(1.03), FT(1.05))
        @test StableTwoStream(FT; dual_series_limit = qmax_inside).dual_series_limit === qmax_inside
        @test_throws ArgumentError StableTwoStream(FT; dual_series_limit = qmax_outside)
    end
    @test_throws ArgumentError layer_response(StableTwoStream(Float32), pifm_canopy_rates(0.1, 0.05, 0.5, 0.6, 0.8), 1.0)
    @test_throws ArgumentError StableTwoStream(0.5, 53, 1.0f-7, 1.0e-4)
    @test_throws ArgumentError LayerResponse(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7f0)
    # Workspaces: shapes, precision, aliasing, albedo range
    m = StableTwoStream()
    r = pifm_canopy_rates(0.1, 0.05, 0.5, 0.6, 0.8)
    layers = [layer_response(m, r, a) for a in (0.5, 1.0)]
    ws = ColumnResponseWorkspace(Float64, 2)
    @test_throws DimensionMismatch solve_column_responses!(ColumnResponseWorkspace(Float64, 3), layers, 0.1, 0.1, true)
    @test_throws ArgumentError solve_column_responses!(ColumnResponseWorkspace(Float32, 2), layers, 0.1, 0.1, true)
    @test_throws ArgumentError solve_column_responses!(ws, layers, 1.2, 0.1, true)
    @test_throws ArgumentError solve_column_responses!(ws, layers, 0.1, NaN, true)
    @test_throws ArgumentError ColumnResponseWorkspace(Float64, -1)
    buf = zeros(3)
    @test_throws ArgumentError ColumnResponseWorkspace(zeros(2), zeros(2), buf, buf, zeros(3))
    @test_throws DimensionMismatch ColumnResponseWorkspace(zeros(2), zeros(2), zeros(4), zeros(4), zeros(4))
    # Independently typed buffers: Vectors next to views of other arrays, same bits.
    store = zeros(9)
    wsm = ColumnResponseWorkspace(zeros(2), view(store, 1:2), zeros(3), view(store, 3:5), reversed(zeros(3)))
    s_plain = solve_column_responses!(ws, layers, 0.2, 0.1, true)
    s_mixed = solve_column_responses!(wsm, layers, 0.2, 0.1, true)
    @test s_mixed.direct_absorption == s_plain.direct_absorption
    @test s_mixed.diffuse_absorption == s_plain.diffuse_absorption
    @test all(getfield(s_mixed, f) === getfield(s_plain, f) for f in (:ground_direct, :ground_diffuse, :reflected_direct, :reflected_diffuse))
    @test_throws ArgumentError ColumnResponseWorkspace(zeros(2), view(store, 1:2), zeros(3), view(store, 2:4), zeros(3))
    # Shared storage through different parent objects (review case: a reshape of a
    # matrix is a new Array on the same memory) is rejected ...
    p = zeros(3, 3)
    @test_throws ArgumentError ColumnResponseWorkspace(view(reshape(p, 9), 2:3), zeros(2), view(p, 1:3, 1),
        zeros(3), zeros(3))
    # ... while disjoint views of one parent, and reversed views of distinct vectors,
    # are still accepted.
    q = zeros(13)
    wsq = ColumnResponseWorkspace(view(q, 1:2), view(q, 3:4), view(q, 5:7), view(q, 8:10), view(q, 11:13))
    @test solve_column_responses!(wsq, layers, 0.2, 0.1, true).direct_absorption == s_plain.direct_absorption
    @test ColumnResponseWorkspace(reversed(zeros(2)), reversed(zeros(2)), reversed(zeros(3)), reversed(zeros(3)),
        reversed(zeros(3))) isa ColumnResponseWorkspace
    # Empty column: the ground alone.
    s0 = solve_column_responses!(ColumnResponseWorkspace(Float64, 0), LayerResponse{Float64}[], 0.3, 0.2, true)
    @test (s0.ground_direct, s0.reflected_direct, s0.ground_diffuse, s0.reflected_diffuse) === (0.7, 0.3, 0.8, 0.2)
end

# Rates of one layer for the closure ensemble: PIFM (scalar G or G_dir ≠ G_hemi) and
# 4SAIL (unclumped and clumped, Ω ∈ {0, 1e-3, 0.65, 1}), for physical leaves.
function ensemble_rates(rng, ::Type{FT}, kind, μ, geoms) where {FT}
    ρ = FT(0.5unif(rng))
    τ = unif(rng) < 0.25 ? one(FT) - ρ : FT(0.45unif(rng))
    if kind == 1
        return pifm_canopy_rates(ρ, τ, FT(unif(rng)), FT(unif(rng)), μ)
    elseif kind == 2
        return pifm_canopy_rates(ρ, τ, FT(unif(rng)), FT(unif(rng)), FT(unif(rng)), μ)
    end
    geom = geoms[upto(rng, length(geoms))]
    kind == 3 && return foursail_canopy_rates(geom, ρ, τ)
    Ω = (zero(FT), FT(1e-3), FT(0.65), one(FT))[upto(rng, 4)]
    return foursail_canopy_rates(geom, ρ, τ, Ω)
end

@testset "StableTwoStream energy closure and horizon convention ($FT)" for FT in (Float32, Float64)
    rng = SplitMix(2026)
    m = StableTwoStream(FT)
    geoms = [FourSAILGeometry(lad; sza_deg = FT(sza), vza_deg = zero(FT), raa_deg = zero(FT))
             for lad in (spherical_leaves(), planophile_leaves(), erectophile_leaves()) for sza in (20, 60, 85)]
    worst_layer = worst_column = 0.0      # largest defect / bound
    largest_defect = 0.0                  # in eps, for information
    negative = 0
    for trial in 1:3000
        n = upto(rng, 30)
        thin = trial % 3 == 0
        μ = FT(trial % 5 == 0 ? 10.0^(-3 + 2unif(rng)) : 0.05 + 0.95unif(rng))
        # Rate sources: column-uniform PIFM (as before), layer-varying PIFM with
        # G_dir ≠ G_hemi, layer-varying 4SAIL unclumped, layer-varying 4SAIL clumped.
        kind = mod1(trial, 4)
        uniform = kind == 1 ? ensemble_rates(rng, FT, 1, μ, geoms) : nothing
        rates = [uniform === nothing ? ensemble_rates(rng, FT, kind, μ, geoms) : uniform for _ in 1:n]
        areas = [thin ? FT(10.0^(-10 + 8unif(rng))) : FT(8unif(rng)) for _ in 1:n]
        layers = [layer_response(m, r, a) for (r, a) in zip(rates, areas)]
        for (l, r, a) in zip(layers, rates, areas)
            negative += (l.direct_absorptance < 0) + (l.diffuse_absorptance < 0)
            bound = closure_bounds(m, r, a)
            e_dif = Float64(abs(big(l.reflection) + big(l.transmission) + big(l.diffuse_absorptance) - 1) / eps(FT))
            e_dir = Float64(abs(big(l.beam_up) + big(l.beam_down) + big(l.beam_transmission) +
                                big(l.direct_absorptance) - 1) / eps(FT))
            worst_layer = max(worst_layer, e_dif / bound.diffuse, e_dir / bound.direct)
            largest_defect = max(largest_defect, e_dif, e_dir)
        end
        c = column_closure(m, rates, areas, layers, FT(unif(rng)), FT(unif(rng)))
        negative += count(<(0), c.sol.direct_absorption) + count(<(0), c.sol.diffuse_absorption)
        worst_column = max(worst_column, c.e_dir / c.bound_dir, c.e_dif / c.bound_dif)
    end
    @test negative == 0
    @test worst_layer <= 1
    @test worst_column <= 1
    @info "StableTwoStream closure ensemble ($FT): largest layer defect $(largest_defect) eps; " *
          "largest defect / derived bound: layer $(round(worst_layer; digits = 3)), column $(round(worst_column; digits = 3))"
    # Review case: a nearly reflecting layer over white ground. The beam, weakly
    # intercepted (G_dir ≪ G_hemi), reaches the ground and its diffuse reflection is
    # trapped between ground and layer (flux weight 1/(1 - R) well above 2); the
    # flux-weighted estimate covers it.
    for ρ in (FT(0.9), FT(0.6))
        r = pifm_canopy_rates(ρ, one(FT) - ρ - FT(1e-4), FT(0.05), one(FT), FT(0.5), FT(0.7))
        areas = FT[8, 0.5]
        layers = [layer_response(m, r, a) for a in areas]
        c = column_closure(m, [r, r], areas, layers, one(FT), one(FT))
        @test c.weight > 2
        @test c.e_dir <= c.bound_dir && c.e_dif <= c.bound_dif
    end
    # Horizon: every direct quantity is +0.0; the diffuse response does not change.
    rates = pifm_canopy_rates(FT(0.1), FT(0.05), FT(0.5), FT(0.6), zero(FT))
    layers = [layer_response(m, rates, FT(a)) for a in (0.3, 1e-7, 2.0)]
    up = solve_column_responses!(ColumnResponseWorkspace(FT, 3), layers, FT(0.2), FT(0.1), true)
    upd = (copy(up.diffuse_absorption), up.ground_diffuse, up.reflected_diffuse)
    down = solve_column_responses!(ColumnResponseWorkspace(FT, 3), layers, FT(0.2), FT(0.1), false)
    @test all(x -> x === zero(FT), down.direct_absorption)
    @test (down.ground_direct, down.reflected_direct) === (zero(FT), zero(FT))
    @test (down.diffuse_absorption, down.ground_diffuse, down.reflected_diffuse) == upd
end

@testset "μ = 0 rates carry K = 0 and pair with has_beam = false ($FT)" for FT in (Float32, Float64)
    m = StableTwoStream(FT)
    ρ, τ, G, β = FT(0.12), FT(0.08), FT(0.5), FT(0.6)
    areas = FT[0.4, 1.7, 3.0]
    r_horizon = pifm_canopy_rates(ρ, τ, G, β, zero(FT))
    # The sentinel is the rate set of leaves with no projection toward the sun.
    @test r_horizon === pifm_canopy_rates(ρ, τ, zero(FT), G, β, FT(0.7))
    layers = [layer_response(m, r_horizon, a) for a in areas]
    @test all(l -> l.beam_transmission === one(FT) && l.direct_absorptance === zero(FT), layers)
    # Paired with has_beam = false: no direct quantity at all.
    s = solve_column_responses!(ColumnResponseWorkspace(FT, 3), layers, FT(0.3), FT(0.2), false)
    @test all(x -> x === zero(FT), s.direct_absorption)
    @test (s.ground_direct, s.reflected_direct) === (zero(FT), zero(FT))
    @test all(>(zero(FT)), s.diffuse_absorption)
    # Misuse documented in solve_column_responses!: with has_beam = true the unit beam
    # reaches the ground unattenuated (zero-projection leaves, not a sun at the horizon).
    ws = ColumnResponseWorkspace(FT, 3)
    solve_column_responses!(ws, layers, FT(0.3), FT(0.2), true)
    @test ws.beam[end] === one(FT)
end

@testset "StableTwoStream physical limits and invariants ($FT)" for FT in (Float32, Float64)
    setprecision(BigFloat, 256) do
        m = StableTwoStream(FT)

        # 1. Black leaves (ρ = τ = 0): b = s_b = s_f = 0, beam_absorptance = 1, so R, u and d
        # are exact zeros; T, A_dif, T_beam and A_dir follow Beer–Lambert.
        for (Gd, Gh, μ, L) in ((0.5, 0.5, 0.8, 0.3), (0.7, 0.5, 0.4, 2.5), (0.2, 0.9, 1.0, 1e-6))
            r = pifm_canopy_rates(zero(FT), zero(FT), FT(Gd), FT(Gh), FT(0.6), FT(μ))
            l = layer_response(m, r, FT(L))
            tol = layer_budgets(m, r, FT(L))
            @test all(iszero, (l.reflection, l.beam_up, l.beam_down))   # u = -up·t may be -0.0
            τd, τb = big(r.absorption) * big(FT(L)), big(r.extinction) * big(FT(L))
            @test close_to(l.transmission, exp(-τd), tol.transmission, FT)
            @test close_to(l.diffuse_absorptance, -expm1(-τd), tol.diffuse_absorptance, FT)
            @test close_to(l.beam_transmission, exp(-τb), tol.beam_transmission, FT)
            @test close_to(l.direct_absorptance, -expm1(-τb), tol.direct_absorptance, FT)
        end
        # Black-leaf column over unequal ground albedos.
        rates = [pifm_canopy_rates(zero(FT), zero(FT), FT(g), FT(0.5), FT(0.6), FT(0.7)) for g in (0.3, 0.6, 0.9)]
        areas = FT[0.4, 1.1, 0.25]
        layers = [layer_response(m, r, a) for (r, a) in zip(rates, areas)]
        αd, αf = FT(0.3), FT(0.2)
        s = solve_column_responses!(ColumnResponseWorkspace(FT, 3), layers, αd, αf, true)
        τdif = sum(big(r.absorption) * big(a) for (r, a) in zip(rates, areas))
        τdir = sum(big(r.extinction) * big(a) for (r, a) in zip(rates, areas))
        tol = column_rtol(FT, budgets_of(m, rates, areas))
        @test close_to(s.reflected_diffuse, big(αf) * exp(-2τdif), tol, FT)
        @test close_to(s.reflected_direct, big(αd) * exp(-(τdir + τdif)), tol, FT)
        @test close_to(s.ground_diffuse, (1 - big(αf)) * exp(-τdif), tol, FT)
        @test close_to(s.ground_direct, (1 - big(αd)) * exp(-τdir), tol, FT)

        # 2. Conservative leaves (ρ + τ = 1): absorption = beam_absorptance = 0, so both
        # absorptances are exact zeros (every term carries a zero factor);
        # R = bL/(1 + bL), T = 1/(1 + bL), u + d = 1 - exp(-kL).
        for (ρ, Gd, μ, L) in ((0.6, 0.5, 0.8, 0.3), (0.3, 0.7, 0.4, 2.5), (0.45, 0.5, 1.0, 1e-6))
            r = pifm_canopy_rates(FT(ρ), one(FT) - FT(ρ), FT(Gd), FT(0.5), FT(0.6), FT(μ))
            @test (r.absorption, r.beam_absorptance) === (zero(FT), zero(FT))
            l = layer_response(m, r, FT(L))
            tol = layer_budgets(m, r, FT(L))
            @test (l.direct_absorptance, l.diffuse_absorptance) === (zero(FT), zero(FT))
            bL = big(r.backscatter) * big(FT(L))
            @test close_to(l.reflection, bL / (1 + bL), tol.reflection, FT)
            @test close_to(l.transmission, 1 / (1 + bL), tol.transmission, FT)
            # u + d: two nonnegative numbers and one rounded addition.
            @test close_to(l.beam_up + l.beam_down, -expm1(-big(r.extinction) * big(FT(L))),
                max(tol.beam_up, tol.beam_down) + eps(FT) / 2, FT)
        end
        # Conservative column over white ground: nothing is absorbed anywhere, everything
        # is reflected (to the closure tolerance of the column).
        rates = [pifm_canopy_rates(FT(p), one(FT) - FT(p), FT(0.5), FT(0.5), FT(0.6), FT(0.7)) for p in (0.6, 0.3, 0.5)]
        layers = [layer_response(m, r, a) for (r, a) in zip(rates, areas)]
        s = solve_column_responses!(ColumnResponseWorkspace(FT, 3), layers, one(FT), one(FT), true)
        @test all(iszero, s.direct_absorption) && all(iszero, s.diffuse_absorption)
        @test (s.ground_direct, s.ground_diffuse) === (zero(FT), zero(FT))
        tol = column_rtol(FT, budgets_of(m, rates, areas))
        @test close_to(s.reflected_direct, big(1), tol, FT)
        @test close_to(s.reflected_diffuse, big(1), tol, FT)

        # 3. Optically thick layer (L = 200, m L ≈ 180, k L ≈ 170): the semi-infinite
        # two-stream values with a = α + b, m = √(α(α + 2b)):
        # R∞ = b/(a + m), A_dif∞ = 2α/(α + m), u∞ = (s_b + s_f R∞)/(k + m),
        # A_dir∞ = (α_beam k + s_f A_dif∞ + m)/(k + m). Column outputs do not depend on
        # the ground albedo.
        r = pifm_canopy_rates(FT(0.2), FT(0.1), FT(0.6), FT(0.5), FT(0.6), FT(0.7))
        L = FT(200)
        l = layer_response(m, r, L)
        rb = bigrates(r)
        α, b, a = rb.absorption, rb.backscatter, rb.absorption + rb.backscatter
        mm = sqrt(α * (α + 2b))
        R∞ = b / (a + mm)
        A∞ = 2α / (α + mm)
        u∞ = (rb.beam_up + rb.beam_down * R∞) / (rb.extinction + mm)
        D∞ = (rb.beam_absorptance * rb.extinction + rb.beam_down * A∞ + mm) / (rb.extinction + mm)
        tol = layer_budgets(m, r, L)
        @test close_to(l.reflection, R∞, tol.reflection, FT)
        @test close_to(l.diffuse_absorptance, A∞, tol.diffuse_absorptance, FT)
        @test close_to(l.beam_up, u∞, tol.beam_up, FT)
        @test close_to(l.direct_absorptance, D∞, tol.direct_absorptance, FT)
        ctol = column_rtol(FT, [tol])
        for soil in (zero(FT), FT(0.5), one(FT))
            s = solve_column_responses!(ColumnResponseWorkspace(FT, 1), [l], soil, soil, true)
            @test close_to(s.reflected_diffuse, R∞, ctol, FT)
            @test close_to(s.reflected_direct, u∞, ctol, FT)
            @test close_to(sum(s.diffuse_absorption), A∞, ctol, FT)
            @test close_to(sum(s.direct_absorption), D∞, ctol, FT)
        end

        # 4. Reciprocity of transmission (Stokes) through an inhomogeneous stack over black
        # ground, and subdivision (a layer of area L₁ + L₂ is the two layers added).
        rates = [pifm_canopy_rates(FT(0.1), FT(0.05), FT(0.3), FT(0.5), FT(0.6), FT(0.8)),
                 pifm_canopy_rates(FT(0.45), FT(0.4), FT(0.7), FT(0.6), FT(0.3), FT(0.8)),
                 foursail_canopy_rates(FourSAILGeometry(planophile_leaves(); sza_deg = FT(40),
                     vza_deg = zero(FT), raa_deg = zero(FT)), FT(0.3), FT(0.25), FT(0.7))]
        areas = FT[0.7, 1.3, 2.2]
        layers = [layer_response(m, r, a) for (r, a) in zip(rates, areas)]
        down = solve_column_responses!(ColumnResponseWorkspace(FT, 3), layers, zero(FT), zero(FT), true)
        up = solve_column_responses!(ColumnResponseWorkspace(FT, 3), reverse(layers), zero(FT), zero(FT), true)
        tol = column_rtol(FT, budgets_of(m, rates, areas))
        @test close_to(down.ground_diffuse, big(up.ground_diffuse), 2tol, FT)
        for r in rates
            L1, L2 = FT(0.75), FT(1.25)    # exact sum 2
            whole = [layer_response(m, r, L1 + L2)]
            parts = [layer_response(m, r, L1), layer_response(m, r, L2)]
            for soil in (FT(0.1), FT(0.4))
                sw = solve_column_responses!(ColumnResponseWorkspace(FT, 1), whole, soil, soil, true)
                sp = solve_column_responses!(ColumnResponseWorkspace(FT, 2), parts, soil, soil, true)
                tol = column_rtol(FT, budgets_of(m, [r], [L1 + L2])) + column_rtol(FT, budgets_of(m, [r, r], [L1, L2]))
                for f in (:ground_direct, :ground_diffuse, :reflected_direct, :reflected_diffuse)
                    @test close_to(getfield(sp, f), big(getfield(sw, f)), tol, FT)
                end
                @test close_to(sum(sp.direct_absorption), big(sum(sw.direct_absorption)), tol, FT)
                @test close_to(sum(sp.diffuse_absorption), big(sum(sw.diffuse_absorption)), tol, FT)
            end
        end
    end
end

@testset "StableTwoStream against exact AnalyticTwoStream values ($FT)" for FT in (Float32, Float64)
    setprecision(BigFloat, 256) do
        # Regimes: generic, near conservative (1 - ω ≈ 1e-6), grazing sun (μ = 1e-3),
        # near resonant (k equal to m to rounding); thin, moderate and thick layers; the
        # default thin_norm, its upper bound 1, the interior value 1/8 and its lower bound
        # eps(FT)^(1/4).
        Gd, Gh, β = FT(0.5), FT(0.5), FT(0.6)
        generic = (FT(0.1), FT(0.05), Gd, Gh, β, FT(0.8))
        nearcons = (FT(0.5), FT(0.5) - FT(1e-6), Gd, Gh, β, FT(0.8))
        grazing = (FT(0.1), FT(0.05), Gd, Gh, β, FT(1e-3))
        r_g = pifm_canopy_rates(generic...)
        mres = sqrt(big(r_g.absorption) * (big(r_g.absorption) + 2big(r_g.backscatter)))
        resonant = (FT(0.1), FT(0.05), Gd, Gh, β, FT(big(Gd) / mres))
        cases = [pifm_canopy_rates(c...) for c in (generic, nearcons, grazing, resonant)]
        @test isapprox(cases[4].extinction, Float64(mres); rtol = 4eps(FT))
        for thin_norm in (FT(0.5), one(FT), FT(0.125), CanopyRadiation._min_thin_norm(FT)),
                r in cases, L in (FT(1e-8), FT(0.3), FT(2))
            m = StableTwoStream(FT; thin_norm)
            l = layer_response(m, r, L)
            ref = analytic_response(r, L)
            tol = layer_budgets(m, r, L)
            for f in RESPONSE_FIELDS
                @test close_to(getfield(l, f), getfield(ref, f), getfield(tol, f), FT)
            end
        end
        # Columns: absorption of unit direct and unit diffuse irradiance per layer, ground
        # absorption and top reflection, against solve_column of the exact operators
        # (direct = soil = diffuse albedo). The beam-partition defect of each layer adds
        # defect · (1 - T_beam) · (beam at its top) to its direct absorption.
        m = StableTwoStream(FT)
        areas = FT[0.3, 0.5, 1e-8, 0.7]   # layer reflectances ≤ 1/2 (see column_rtol)
        rates = cases
        layers = [layer_response(m, r, a) for (r, a) in zip(rates, areas)]
        refs = [analytic_response(r, a) for (r, a) in zip(rates, areas)]
        ops = [x.operator for x in refs]
        tol = column_rtol(FT, budgets_of(m, rates, areas))
        for soil in (zero(FT), FT(0.2), FT(0.5))
            s = solve_column_responses!(ColumnResponseWorkspace(FT, 4), layers, soil, soil, true)
            cd = solve_column(ops, BigFloat(1), BigFloat(0), big(soil))
            cf = solve_column(ops, BigFloat(0), BigFloat(1), big(soil))
            top_beam = cumprod([BigFloat(1); [o.beam_transmission for o in ops[1:(end - 1)]]])
            for i in eachindex(layers)
                ref_dir = cd.absorption[i] + refs[i].defect * (1 - ops[i].beam_transmission) * top_beam[i]
                @test close_to(s.direct_absorption[i], ref_dir, tol, FT)
                @test close_to(s.diffuse_absorption[i], cf.absorption[i], tol, FT)
            end
            @test close_to(s.ground_direct, cd.ground, tol, FT)
            @test close_to(s.reflected_direct, cd.up[1], tol, FT)
            @test close_to(s.ground_diffuse, cf.ground, tol, FT)
            @test close_to(s.reflected_diffuse, cf.up[1], tol, FT)
        end
    end
end

@testset "StableTwoStream inference and zero allocations ($FT)" for FT in (Float32, Float64)
    m = StableTwoStream(FT)
    r = pifm_canopy_rates(FT(0.1), FT(0.05), FT(0.5), FT(0.6), FT(0.8))
    layers = [layer_response(m, r, FT(a)) for a in (0.5, 1e-6, 3.0)]
    ws = ColumnResponseWorkspace(FT, 3)
    n = 3
    wsr = ColumnResponseWorkspace(reversed(zeros(FT, n)), reversed(zeros(FT, n)),
        reversed(zeros(FT, n + 1)), reversed(zeros(FT, n + 1)), reversed(zeros(FT, n + 1)))
    @test (@inferred StableTwoStream(FT)) isa StableTwoStream{FT}
    @test (@inferred layer_response(m, r, FT(1.2))) isa LayerResponse{FT}
    @test (@inferred layer_operator(m, r, FT(1.2))) isa LayerOperator{FT}
    @test (@inferred solve_column_responses!(ws, layers, FT(0.2), FT(0.1), true)).ground_direct isa FT
    @test (@inferred solve_column_responses!(wsr, reversed(layers), FT(0.2), FT(0.1), true)).ground_direct isa FT
    alloc_resp(m, r, a) = @allocated layer_response(m, r, a)
    alloc_solve(ws, l, a, b) = @allocated solve_column_responses!(ws, l, a, b, true)
    rl = reversed(layers)
    measure() = (alloc_resp(m, r, FT(1.2)), alloc_resp(m, r, FT(1e-8)), alloc_resp(m, r, FT(7)),
        alloc_solve(ws, layers, FT(0.2), FT(0.1)), alloc_solve(wsr, rl, FT(0.2), FT(0.1)))
    measure()
    @test all(iszero, measure())
end

@testset "StableTwoStream ForwardDiff: optics, area, albedo, closure; conservative limit" begin
    # A weighted sum of every output of a two-layer column.
    function column_functional(x, ::Type{P}) where {P}
        ρ, τ, A, ad, af = x
        r = pifm_canopy_rates(ρ, τ, P(0.5), P(0.6), P(0.7))
        m = StableTwoStream(P)
        layers = [layer_response(m, r, A), layer_response(m, r, 2A)]
        s = solve_column_responses!(ColumnResponseWorkspace(eltype(x), 2), layers, ad, af, true)
        return s.direct_absorption[1] + 2s.direct_absorption[2] + 3s.diffuse_absorption[1] +
               P(1.5) * s.diffuse_absorption[2] + s.ground_direct + P(0.7) * s.reflected_diffuse +
               P(0.4) * s.ground_diffuse + P(0.9) * s.reflected_direct
    end
    f64(x) = column_functional(x, Float64)
    fbig(x) = column_functional(x, BigFloat)
    h = BigFloat(10)^(-25)
    function reference_gradient(f, x; one_sided = false)
        xb = BigFloat.(x)
        return map(eachindex(xb)) do j
            xm = copy(xb); xm[j] -= h
            one_sided && return Float64((f(xb) - f(xm)) / h)
            xp = copy(xb); xp[j] += h
            Float64((f(xp) - f(xm)) / (2h))
        end
    end
    # Generic, thin layer and near-conservative points: AD equals the derivative (BigFloat
    # differences of the same arithmetic), and the dual value equals the float value.
    for x in ([0.1, 0.05, 0.8, 0.2, 0.15], [0.1, 0.05, 3e-7, 0.2, 0.15], [0.55, 0.449999999, 0.8, 0.2, 0.15])
        g = ForwardDiff.gradient(f64, x)
        @test all(isfinite, g)
        @test isapprox(g, reference_gradient(fbig, x); rtol = 1e-11, atol = 1e-13)
    end
    # Exactly conservative (ρ + τ = 1 exactly in Float64 and in BigFloat): the closed form
    # would take sqrt(0); the dual path uses the even series and stays finite. The
    # derivative is one-sided from ρ + τ < 1 (backward differences).
    xc = [0.25, 0.75, 0.8, 0.2, 0.15]
    gc = ForwardDiff.gradient(f64, xc)
    @test all(isfinite, gc)
    @test isapprox(gc, reference_gradient(fbig, xc; one_sided = true); rtol = 1e-9, atol = 1e-12)
    @test ForwardDiff.value(f64(ForwardDiff.Dual.(xc, 1.0))) === f64(xc)
    # Derivative with respect to the diffuse absorption rate at exactly zero (series
    # branch at q = 0): finite and equal to the forward difference.
    m = StableTwoStream()
    dA(α) = layer_response(m, CanopyRates(α, 0.3, 0.1, 0.15, 0.6, 0.0), 1.3).diffuse_absorptance
    dAbig(α) = layer_response(StableTwoStream(BigFloat), CanopyRates(α, big"0.3", big"0.1", big"0.15", big"0.6", big"0.0"), big"1.3").diffuse_absorptance
    d0 = ForwardDiff.derivative(dA, 0.0)
    @test isfinite(d0)
    @test isapprox(d0, Float64((dAbig(h) - dAbig(big"0.0")) / h); rtol = 1e-12)
    # Right derivative with respect to area at zero area.
    gA = ForwardDiff.gradient(f64, [0.1, 0.05, 0.0, 0.2, 0.15])
    xb = BigFloat.([0.1, 0.05, 0.0, 0.2, 0.15]); xp = copy(xb); xp[3] += h
    @test isapprox(gA[3], Float64((fbig(xp) - fbig(xb)) / h); rtol = 1e-11)

    # Closure parameters (diffusivity D, backward share β₀) as dual numbers while every
    # optical input stays a plain float; same functional, same tolerance as above.
    function closure_functional(p, ::Type{P}) where {P}
        c = PIFMClosure(P; diffusivity = p[1], isotropic_backscatter_fraction = p[2])
        r = pifm_canopy_rates(c, P(0.12), P(0.3), P(0.6), P(0.5), P(0.6), P(0.7))
        m = StableTwoStream(P)
        layers = [layer_response(m, r, P(0.8)), layer_response(m, r, P(1.6))]
        s = solve_column_responses!(ColumnResponseWorkspace(eltype(r), 2), layers, P(0.2), P(0.15), true)
        return s.direct_absorption[1] + 2s.direct_absorption[2] + 3s.diffuse_absorption[1] +
               P(1.5) * s.diffuse_absorption[2] + s.ground_direct + P(0.7) * s.reflected_diffuse
    end
    for p in ([2.0, 0.375], [1.66, 0.45], [2.4, 0.1])    # interior points (central differences)
        g = ForwardDiff.gradient(q -> closure_functional(q, Float64), p)
        @test all(isfinite, g) && all(!iszero, g)
        @test isapprox(g, reference_gradient(q -> closure_functional(q, BigFloat), p); rtol = 1e-11, atol = 1e-13)
    end
    # Rate level, unclamped branch: ∂γ₂/∂D = (ρ/ω)(1 - (1 - 2β₀) ω), ∂γ₂/∂β₀ = 2 D ρ
    # (times G_hemi), ∂absorption/∂D = G_hemi (1 - ω); each partial is a product of at
    # most 6 rounded operations (tolerance 6 eps).
    ρ, τ, G = 0.05, 0.4, 0.5
    ω = ρ + τ
    J = ForwardDiff.jacobian(p -> (r = pifm_canopy_rates(PIFMClosure(; diffusivity = p[1],
            isotropic_backscatter_fraction = p[2]), ρ, τ, G, G, 0.6, 0.7); [r.absorption, r.backscatter]), [2.0, 0.375])
    @test isapprox(J[1, 1], G * (1 - ω); rtol = 6eps())
    @test J[1, 2] == 0
    @test isapprox(J[2, 1], G * (ρ / ω) * (1 - (1 - 2 * 0.375) * ω); rtol = 6eps())
    @test isapprox(J[2, 2], G * 2 * 2.0 * ρ; rtol = 6eps())
end

@testset "StableTwoStream ForwardDiff: zero beam rates and zero-rate series scaling" begin
    # Tangent tolerance: the tangent of one layer passes through fewer than 64 rounded
    # operations, each contributing at most one rounding of a term no larger than the
    # largest tangent component; so |AD - exact| ≤ 64 eps · max|tangent| (norm-wise).
    tangent_close(g, ref, ::Type{FT}) where {FT} =
        all(isfinite, g) && maximum(abs.(g .- ref)) <= 64 * eps(FT) * maximum(abs, ref)
    outputs(l) = [l.beam_up, l.beam_down, l.beam_transmission, l.direct_absorptance]
    h = BigFloat(10)^(-25)

    # Derivative with respect to G_dir at G_dir = 0 (vertical leaves under a zenith sun),
    # G_hemi > 0: the beam rates are zero in value with nonzero derivative components,
    # so the source series must not stop on the zero primal sums. Reference: BigFloat
    # forward differences (G_dir ≥ 0) of the same arithmetic.
    lay(P, Gd) = layer_response(StableTwoStream(P), pifm_canopy_rates(P(0.2), P(0.1), Gd, P(0.5), P(0.6), one(P)), one(P))
    g = ForwardDiff.derivative(Gd -> outputs(lay(Float64, Gd)), 0.0)
    ref = Float64.((outputs(lay(BigFloat, h)) .- outputs(lay(BigFloat, big(0.0)))) ./ h)
    @test tangent_close(g, ref, Float64)
    @test abs(sum(g)) <= 64 * eps() * maximum(abs, ref)     # tangent of the energy closure
    # The review's AnalyticTwoStream values, printed to six decimals (±5e-7).
    @test all(abs.(g .- [0.124197, 0.087638, -1.0, 0.788166]) .<= 5e-7)

    # Black leaf in Float32 with tiny G_dir: s_b = s_f = 0 in value and B_j underflows
    # after a few terms; the derivative with respect to ρ (one-sided, ρ ≥ 0) still
    # needs the full diffuse re-scattering series.
    layb(P, ρ) = layer_response(StableTwoStream(P), pifm_canopy_rates(ρ, zero(P), P(1.0f-10), P(0.5f0), P(0.6f0), one(P)), one(P))
    gb = ForwardDiff.derivative(ρ -> outputs(layb(Float32, ρ)), 0.0f0)
    refb = Float64.((outputs(layb(BigFloat, h)) .- outputs(layb(BigFloat, big(0.0)))) ./ h)
    @test tangent_close(Float64.(gb), refb, Float32)

    # Tiny nonzero beam near conservative scattering (review case): PIFM ρ = 0.25,
    # τ = 0.75, G_dir = 1e-20, G_hemi = β = 0.5, μ = area = 1. The values of the source
    # terms converge after a few terms while their derivative components are still
    # filling, so dual numbers run the full series. Reference: the inward (ρ + τ < 1)
    # BigFloat difference of exact AnalyticTwoStream values (about 7.65625e-21; the
    # stop-on-values rule gave 7.6809e-21).
    up_stable(ρ) = layer_response(StableTwoStream(), pifm_canopy_rates(ρ, 0.75, 1e-20, 0.5, 0.5, 1.0), 1.0).beam_up
    up_exact(ρ) = layer_operator(AnalyticTwoStream(),
        pifm_canopy_rates(ρ, big(0.75), big(1e-20), big(0.5), big(0.5), big(1.0)), big(1.0)).beam_up
    gt = ForwardDiff.derivative(up_stable, 0.25)
    reft = Float64((up_exact(big(0.25)) - up_exact(big(0.25) - h)) / h)
    @test tangent_close([gt], [reft], Float64)
    @test isapprox(reft, 7.65625e-21; rtol = 1e-5)

    # Zero rates in the largest admitted layer with a dual beam_absorptance: q is formed
    # from the optical depths absorption·h and backscatter·h, so no 0 · Inf appears.
    for f in (l -> l.diffuse_absorptance, l -> l.direct_absorptance, l -> l.transmission)
        d = ForwardDiff.derivative(a -> f(layer_response(StableTwoStream(), CanopyRates(0.0, 0.0, 0.0, 0.0, 0.0, a),
            CanopyRadiation.STABLE_MAX_LAYER_AREA)), 0.3)
        @test d == 0     # not NaN
    end
end

@testset "StableTwoStream layer-area domain ($FT)" for FT in (Float32, Float64)
    m = StableTwoStream(FT)
    amax = FT(CanopyRadiation.STABLE_MAX_LAYER_AREA)
    rates = pifm_canopy_rates(FT(0.25), FT(0.75), FT(0.5), FT(0.5), FT(1))
    # Areas beyond the documented bound are rejected by both entry points (huge areas
    # gave 0 · Inf in the path integral and an ill-conditioned conservative column).
    for bad in (nextfloat(amax), FT(1e8), FT(1e20), FT(Inf), FT(NaN), -eps(FT))
        @test_throws ArgumentError layer_response(m, rates, bad)
        @test_throws ArgumentError layer_operator(m, rates, bad)
    end
    # At the bound a conservative layer stays finite and closes: R + T = 1 and the
    # beam partition sums to one (budgets from the layer's own error model).
    r = layer_response(m, rates, amax)
    @test all(isfinite, (r.reflection, r.transmission, r.beam_up, r.beam_down,
        r.beam_transmission, r.direct_absorptance, r.diffuse_absorptance))
    @test r.direct_absorptance == 0 && r.diffuse_absorptance == 0
    @test r.reflection + r.transmission ≈ 1 atol = 64eps(FT)
    @test r.beam_up + r.beam_down + r.beam_transmission ≈ 1 atol = 64eps(FT)
end
