#!/usr/bin/env julia
# Demo for the tiered compilation PR.
#
# Run with the in-tree julia from the repo root:
#
#     ./julia contrib/tier_demo.jl
#
# Spawns child processes that execute an identical LinearAlgebra TTFX
# workload under three configurations:
#
#   (1) baseline -O2  — every function compiled at -O2 up front
#   (2) baseline -O0  — every function compiled at -O0, no promotion
#   (3) tiered T0=-O0 — cold code at -O0, hot code promoted to -O3 by the
#                       background tier worker
#
# Reports median wall time per config and the tier worker's enqueue / queue
# / swap counts so you can see promotion actually happen.

using Printf

const JULIA = joinpath(@__DIR__, "..", "julia")

const WORKLOAD = raw"""
    # Simulate a PrecompileTools-style workload: many Val{N}-parameterized
    # specializations. Body is intentionally small + @noinline so each
    # (T, Val{N}) survives as a distinct CI that the tier probe can see;
    # bigger inlinable bodies caused inference/concrete-eval to fold most
    # call sites away, leaving nothing to promote. LLVM at -O2 still
    # unrolls/vectorizes the inner muladd loop versus -O0, which is what
    # makes the hot pass show a clear post-promotion win.
    @noinline function loopwork(x::T, ::Val{N}) where {T, N}
        s = zero(T); t = zero(T)
        for i in 1:N
            y = T(i)
            s = muladd(y, x, s)
            t = muladd(y, y, t)
        end
        s - t
    end

    leaf_types = (Float64, Float32, Float16, Int32, Int64, UInt32, Int16, UInt64)

    # Run the parameterized loop once for each (T, Val{N}). `mult` scales
    # how much work this pass does — the cold pass uses mult=1 (just enough
    # to trip tier promotion), the hot pass uses a big mult so steady-state
    # codegen quality shows up in the wall time.
    function run_pass(mult)
        s = 0.0
        for N in 1:80
            v = Val(N)
            for T in leaf_types
                x = T(N % 100 + 1)
                for _ in 1:(40 * mult)
                    s += Float64(loopwork(x, v))
                end
            end
        end
        s
    end

    # --- COLD pass: includes JIT compilation cost (TTFX) ---
    cold = @timed run_pass(1)

    # Drain async T1 promotions before the hot pass so steady-state
    # numbers reflect the post-promotion code.
    ccall(:jl_tier_drain, Cvoid, ())

    # --- HOT pass: everything already compiled (steady state). Heavy
    # multiplier so the -O0-vs-O2 codegen quality gap is measurable.
    hot = @timed run_pass(200)

    calls = Ref{UInt64}(0); wins = Ref{UInt64}(0)
    pushes = Ref{UInt64}(0); pops = Ref{UInt64}(0); drops = Ref{UInt64}(0)
    ccall(:jl_tier_get_stats, Cvoid, (Ptr{UInt64}, Ptr{UInt64}), calls, wins)
    ccall(:jl_tier_get_queue_stats, Cvoid,
          (Ptr{UInt64}, Ptr{UInt64}, Ptr{UInt64}), pushes, pops, drops)
    swaps = ccall(:jl_tier_get_swaps, UInt64, ())
    println("COLD_WALL=",    round(cold.time,         digits=4))
    println("COLD_COMPILE=", round(cold.compile_time, digits=4))
    println("HOT_WALL=",     round(hot.time,          digits=4))
    println("CALLS=", calls[])
    println("WINS=", wins[])
    println("PUSHES=", pushes[])
    println("POPS=", pops[])
    println("SWAPS=", swaps[])
"""

function run_config(label, env; optlevel=2, compile=nothing, reps=3)
    cold_walls = Float64[]; cold_comps = Float64[]; hot_walls = Float64[]
    calls = wins = pushes = pops = swaps = 0
    for _ in 1:reps
        fullenv = copy(ENV)
        merge!(fullenv, env)
        io = IOBuffer()
        # --pkgimages=no forces fresh JIT of the package code so there's
        # actually compile work for the tier system to operate on. With
        # pkgimages on, `using LinearAlgebra` just loads cached native code
        # and tier_calls is 0 — accurate but uninteresting.
        extra = compile === nothing ? `` : `--compile=$compile`
        cmd = `$JULIA --startup-file=no --pkgimages=no -O$optlevel $extra -e $WORKLOAD`
        run(pipeline(setenv(cmd, fullenv); stdout=io, stderr=stderr))
        out = String(take!(io))
        parse_line(key) = parse(Float64,
            split(only(filter(startswith(key * "="), split(out, '\n'))), '=')[2])
        push!(cold_walls, parse_line("COLD_WALL"))
        push!(cold_comps, parse_line("COLD_COMPILE"))
        push!(hot_walls,  parse_line("HOT_WALL"))
        calls  = Int(parse_line("CALLS"))
        wins   = Int(parse_line("WINS"))
        pushes = Int(parse_line("PUSHES"))
        pops   = Int(parse_line("POPS"))
        swaps  = Int(parse_line("SWAPS"))
    end
    med(xs) = (sort!(xs); xs[(end + 1) ÷ 2])
    (; label,
       cold_wall=med(cold_walls), cold_comp=med(cold_comps),
       hot_wall=med(hot_walls),
       calls, wins, pushes, pops, swaps)
end

# One throwaway run to settle pkg precompile state and disk cache.
print("warming up... "); flush(stdout)
run_config("warmup", Dict("JULIA_TIER_CODEGEN" => "0"); reps=1)
println("done")

results = [
    run_config("baseline -O2", Dict("JULIA_TIER_CODEGEN" => "0"); optlevel=2),
    run_config("baseline -O0", Dict("JULIA_TIER_CODEGEN" => "0"); optlevel=0),
    # Threshold pinned to UINT32_MAX: T0 codegen runs and the prologue probe
    # fires, but nothing ever crosses the threshold so no enqueue / no
    # background -O3 work. Isolates T0+probe overhead from worker contention.
    run_config("tiered, worker paused",
               Dict("JULIA_TIER_T0_OPTLEVEL" => "0",
                    "JULIA_TIER_THRESHOLD" => string(typemax(UInt32))); optlevel=2),
    run_config("tiered T0=-O0, thr=10",
               Dict("JULIA_TIER_T0_OPTLEVEL" => "0",
                    "JULIA_TIER_THRESHOLD" => "1"); optlevel=2),
    # Interpreter-as-T0: JULIA_TIER_T0_INTERPRET=1 installs
    # jl_fptr_interpret_call on each newly-inferred CI at jl_mi_cache_insert
    # time (i.e. before any codegen sees it). Because invoke is then non-NULL
    # with specptr=NULL, codegen of callers emits indirect jl_invoke dispatch
    # and never JITs native code for these CIs at all. The interpreter probes
    # via jl_tier_enqueue_mi, so the tier worker still promotes hot CIs to
    # native -O3 and atomically swaps them in. Unlike --compile=min this only
    # affects newly-inferred code, so cached/sysimage code keeps working
    # normally.
    run_config("tiered interp→O3",
               Dict("JULIA_TIER_T0_INTERPRET" => "1",
                    "JULIA_TIER_THRESHOLD" => "1"); optlevel=2),
]

base_cold  = results[1].cold_wall
base_hot   = results[1].hot_wall
base_total = base_cold + base_hot
println()
println("Tiered compilation demo (median of 3)")
println("=" ^ 111)
@printf("  %-24s %8s %8s %8s %8s %8s %8s %8s   %6s\n",
        "config", "cold(s)", "comp(s)", "hot(s)", "total(s)",
        "Δ cold", "Δ hot", "Δ total", "swaps")
for r in results
    total = r.cold_wall + r.hot_wall
    dcold  = round(100 * (r.cold_wall - base_cold)  / base_cold,  digits=1)
    dhot   = round(100 * (r.hot_wall  - base_hot)   / base_hot,   digits=1)
    dtotal = round(100 * (total       - base_total) / base_total, digits=1)
    @printf("  %-24s %8.3f %8.3f %8.3f %8.3f %+7.1f%% %+7.1f%% %+7.1f%%   %6d\n",
            r.label, r.cold_wall, r.cold_comp, r.hot_wall, total,
            dcold, dhot, dtotal, r.swaps)
end
println()
println("Legend:")
println("  cold   — first-run wall time (includes JIT); 25 600 loopwork calls")
println("  comp   — @timed compile_time portion of the cold run")
println("  hot    — heavy second-pass wall time, after jl_tier_drain;")
println("           5 120 000 loopwork calls (200× cold)")
println("  total  — cold + hot (user-perceived end-to-end time)")
println("  swaps  — CIs re-compiled at -O3 and atomically swapped in")
println()
println("Expected: tiered cold ≈ baseline -O0 (cheap T0 codegen),")
println("          tiered hot  ≈ baseline -O2 (post-promotion code is -O3).")
