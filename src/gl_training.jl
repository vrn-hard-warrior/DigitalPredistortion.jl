# PA and DPD model training for GL Models.

"""
    Comment
"""
function estimate_PA!(model::GL_model, algorithm::LS_training, dataset::dataset_DPD, verbose::Bool = false, filepath::String = "")
    (algorithm.n_regressors > model.N_p - 1) && throw(DomainError(algorithm.n_regressors, "Model must have at least 1 regressor. Total number of regressors: $(model.N_p)."))
    
    Φ = compute_measure_matrix(model, dataset.input)
    N = dataset.d_size

    Φ -= repeat(sum(Φ, dims = 1) / N, outer = [N])

    _, _, V = svd(Φ; full = false, alg = LinearAlgebra.QRIteration())
    V = V[:, 1: end - algorithm.n_regressors]
    Φ_app = Φ * V

    γ = pinv(Φ_app) * dataset.target
    model.θ = V * γ

    isempty(filepath) || save_model(model, filepath)

    return nothing
end


function estimate_PA!(model::GL_model, algorithm::LMS_training, dataset::dataset_DPD, verbose::Bool = false, filepath::String = "")
    # Parameters initialization
    θ_PA = deepcopy(model.θ)
    N_epochs = algorithm.N_epochs
    batch_size = algorithm.batch_size
    μ = algorithm.μ
    ϵ = algorithm.ϵ

    N_batches = floor(Int64, dataset.d_size / batch_size)

    input = reshape(dataset.input[1: N_batches * batch_size], batch_size, N_batches)
    target = reshape(dataset.target[1: N_batches * batch_size], batch_size, N_batches)

    verbose && (error = zeros(Float64, N_epochs, N_batches))

    model.θ[1] = eltype(dataset.input)(1 + 0im)

    for n ∈ 1: N_epochs
        for b ∈ 1: N_batches
            Φ = compute_measure_matrix(model, input[:, b])

            output = Φ * model.θ

            error_b = target[:, b] - output

            verbose && (error[n, b] = real(error_b ⋅ error_b) / batch_size)

            model.θ += μ * adjoint(Φ) * error_b / batch_size

            0.0 < norm(θ_PA - model.θ) < ϵ && break
            θ_PA = deepcopy(model.θ)
        end

        verbose && println("Error on $(n) epoch: $(@sprintf("%.10f", sum(error[n, :]) / N_batches))")
    end

    isempty(filepath) || save_model(model, filepath)

    return nothing
end


function estimate_PA!(model::GL_model, algorithm::LS_GN_training, dataset::dataset_DPD, verbose::Bool = false, filepath::String = "")
    # Parameters initialization
    θ = deepcopy(model.θ)
    N = algorithm.N
    ϵ = algorithm.ϵ
    target = dataset.target

    Φ = compute_measure_matrix(model, dataset.input)
    Φ_J = algorithm.μ * pinv(Φ)

    for n ∈ 1: N
        residual = target - Φ * θ

        verbose && println("Error on $(n) iteration: $(@sprintf("%.10f", real(residual ⋅ residual)))")

        model.θ += Φ_J * residual

        0.0 < norm(θ - model.θ) < ϵ && break
        θ = deepcopy(model.θ)
    end

    isempty(filepath) || save_model(model, filepath)

    return nothing
end


function estimate_PA!(model::GL_model, algorithm::OMP_training, dataset::dataset_DPD, verbose::Bool = false, filepath::String = "")
    algorithm.n_max > model.N_p && throw(DomainError(algorithm.n_max, "Number of regressors should not exceed total count: $(model.N_p)."))
    is_fast = algorithm.SSPI
    dtype = typeof(real(dataset.target[1]))

    # Parameters initialization
    Φ = compute_measure_matrix(model, dataset.input)
    support_set = Int64[]
    support_set_mask = zeros(Bool, model.N_p)
    bic = zeros(dtype, algorithm.n_max)
    ΦᴴΦ⁻ = zeros(eltype(dataset.target), 1, 1)

    θ = zeros(eltype(dataset.target), model.N_p, model.N_p)

    Y = deepcopy(dataset.target)
    res = deepcopy(dataset.target)

    N = dataset.d_size

    for n ∈ 1: algorithm.n_max
        corr_set = zeros(dtype, model.N_p)
        corr_set[.!support_set_mask] = abs.(adjoint(Φ[:, .!support_set_mask]) * res)

        idx = argmax(corr_set)

        append!(support_set, idx)
        support_set_mask[idx] = true

        if n == 1
            ΦᴴΦ⁻ = cat([1 / (Φ[:, idx] ⋅ Φ[:, idx])]; dims = 2)
            Φ⁺   = ΦᴴΦ⁻ * adjoint(Φ[:, idx])
        else
            Φ⁺, ΦᴴΦ⁻ = compute_pseudoinverse(Φ, ΦᴴΦ⁻, support_set, is_fast)
        end

        θ[support_set, n] = Φ⁺ * Y

        Ŷ = Φ[:, support_set] * θ[support_set, n]
        res = Y - Ŷ

        σ = real(res ⋅ res) / N

        bic[n] = N * log(σ) + n * log(2 * N)

        verbose && println("Error on $(n) iteration: $(@sprintf("%.10f", real(res ⋅ res)))")
    end

    bic_idx = argmin(bic)
    model.θ = θ[:, bic_idx]

    verbose && println("Training completed. Total number of regressors in sparse model: $(sum(model.θ .!= 0 + 0im))")

    isempty(filepath) || save_model(model, filepath)

    return nothing
end


function estimate_PA!(model::GL_model, algorithm::DOMP_training, dataset::dataset_DPD, verbose::Bool = false, filepath::String = "")
    algorithm.n_max > model.N_p && throw(DomainError(algorithm.n_max, "Number of regressors should not exceed total count: $(model.N_p)."))
    is_fast = algorithm.SSPI
    dtype = typeof(real(dataset.target[1]))

    # Parameters initialization
    Φ = compute_measure_matrix(model, dataset.input)
    support_set = Int64[]
    support_set_mask = zeros(Bool, model.N_p)
    bic = zeros(dtype, algorithm.n_max)
    ΦᴴΦ⁻ = zeros(eltype(dataset.target), 1, 1)

    θ = zeros(eltype(dataset.target), model.N_p, model.N_p)

    Z = deepcopy(Φ)
    Y = deepcopy(dataset.target)
    res = deepcopy(dataset.target)

    N = dataset.d_size

    for n ∈ 1: algorithm.n_max
        Z[:, .!support_set_mask] ./= sqrt.(sum(abs2, Z[:, .!support_set_mask], dims = 1))

        corr_set = zeros(dtype, model.N_p)
        corr_set[.!support_set_mask] = abs.(adjoint(Z[:, .!support_set_mask]) * res)

        idx = argmax(corr_set)

        append!(support_set, idx)
        support_set_mask[idx] = true

        p = adjoint(Z[:, idx]) * Z[:, .!support_set_mask]
        Z[:, .!support_set_mask] -= kron(p, Z[:, idx])

        if n == 1
            ΦᴴΦ⁻ = cat([1 / (Φ[:, idx] ⋅ Φ[:, idx])]; dims = 2)
            Φ⁺   = ΦᴴΦ⁻ * adjoint(Φ[:, idx])
        else
            Φ⁺, ΦᴴΦ⁻ = compute_pseudoinverse(Φ, ΦᴴΦ⁻, support_set, is_fast)
        end

        θ[support_set, n] = Φ⁺ * Y

        Ŷ = Φ[:, support_set] * θ[support_set, n]
        res = Y - Ŷ

        σ = real(res ⋅ res) / N

        bic[n] = N * log(σ) + n * log(2 * N)

        if verbose
            parameters = extract_regressor(model, idx)
            verbose_text = " ( "

            for i ∈ keys(parameters)
                verbose_text = verbose_text * string(i) * " = " * string(parameters[i]) * " "
            end
            verbose_text *= ")"

            println("Error on $(n) iteration: $(@sprintf("%.10f", real(res ⋅ res)))" * verbose_text)
        end
    end

    bic_idx = argmin(bic)
    model.θ = θ[:, bic_idx]

    verbose && println("Training completed. Total number of regressors in sparse model: $(sum(model.θ .!= 0 + 0im))")

    isempty(filepath) || save_model(model, filepath)

    return nothing
end


function estimate_PA!(model::GL_model, algorithm::DOMP_fast_training, dataset::dataset_DPD, verbose::Bool = false, filepath::String = "")
    algorithm.n_max > model.N_p && throw(DomainError(algorithm.n_max, "Number of regressors should not exceed total count: $(model.N_p)."))
    dtype = typeof(real(dataset.target[1]))

    # Parameters initialization
    Φ = compute_measure_matrix(model, dataset.input)
    Τ = Matrix{eltype(dataset.target)}(I, model.N_p, model.N_p)
    support_set = Int64[]
    support_set_mask = zeros(Bool, model.N_p)
    bic = zeros(dtype, algorithm.n_max)

    θ = zeros(eltype(dataset.target), model.N_p, model.N_p)
    θᶻ = zeros(eltype(dataset.target), model.N_p)

    Z = deepcopy(Φ)
    Y = deepcopy(dataset.target)
    res = deepcopy(dataset.target)

    N = dataset.d_size

    R_a = adjoint(Φ) * Φ
    R_c = adjoint(Φ) * Y

    for n ∈ 1: algorithm.n_max
        corr_set = zeros(dtype, model.N_p)
        corr_set[.!support_set_mask] = abs.(R_c[.!support_set_mask]) ./ sqrt.(real(diag(R_a)[.!support_set_mask]))

        idx = argmax(corr_set)

        append!(support_set, idx)
        support_set_mask[idx] = true

        ρᵇ = R_a[idx, .!support_set_mask] / R_a[idx, idx]
        ρˢ = sqrt(real(R_a[idx, idx]))

        Tⁿ = Matrix{eltype(Τ)}(I, model.N_p, model.N_p)
        Tⁿ[idx, idx] = 1 / ρˢ
        Tⁿ[idx, .!support_set_mask] = -ρᵇ
        Τ *= Tⁿ

        #= Z *= Tⁿ =#
        Z[:, .!support_set_mask] -= kron(transpose(ρᵇ), Z[:, idx])
        Z[:, idx] /= ρˢ

        R_c[.!support_set_mask] -= conj(ρᵇ) * R_c[idx]
        R_c[idx] /= ρˢ

        R_a = adjoint(Tⁿ) * R_a * Tⁿ

        θᶻ[support_set_mask] = R_c[support_set_mask]
        θ[:, n] = Τ * θᶻ

        res -= Z[:, idx] * R_c[idx]

        σ = real(res ⋅ res) / N

        bic[n] = N * log(σ) + n * log(2 * N)

        verbose && println("Error on $(n) iteration: $(@sprintf("%.10f", real(res ⋅ res)))")
    end

    bic_idx = argmin(bic)
    model.θ = θ[:, bic_idx]

    verbose && println("Training completed. Total number of regressors in sparse model: $(sum(model.θ .!= 0 + 0im))")

    isempty(filepath) || save_model(model, filepath)

    return nothing
end


function estimate_PA!(model::GL_model, algorithm::RVM_training, dataset::dataset_DPD, verbose::Bool = false, filepath::String = "")
    # Parameters initialization
    α_bound = algorithm.αₜ
    θ_bound = algorithm.θₜ
    N = algorithm.N
    N_data = dataset.d_size
    Y = deepcopy(dataset.target)

    Φ = compute_measure_matrix(model, dataset.input)
    support_set_mask = ones(Bool, model.N_p)

    α = ones(Float64, model.N_p)
    γ = zeros(Float64, model.N_p)
    Σ = zeros(eltype(dataset.input), model.N_p, model.N_p)
    θₘₚ = zeros(eltype(dataset.input), model.N_p)
    β = 10.0 / (real(sum(Y ⋅ Y)) / N_data - abs2(sum(Y) / N_data))

    ΦᴴΦ = adjoint(Φ) * Φ
    Φᴴy = adjoint(Φ) * Y

    for n ∈ 1: N
        A = diagm(α[support_set_mask])
        Σ[support_set_mask, support_set_mask] = pinv(β * ΦᴴΦ[support_set_mask, support_set_mask] + A)
        θₘₚ[support_set_mask] = β * Σ[support_set_mask, support_set_mask] * Φᴴy[support_set_mask]

        support_set_mask = (α .< α_bound) .& (abs.(θₘₚ) .> θ_bound)

        γ[support_set_mask] = 1 .- α[support_set_mask] .* real(diag(Σ))[support_set_mask]

        if algorithm.EM
            α[support_set_mask] = 1 ./ (real(diag(Σ))[support_set_mask] + abs2.(θₘₚ[support_set_mask]))
        else
            α[support_set_mask] = γ[support_set_mask] ./ abs2.(θₘₚ[support_set_mask])
        end

        β = (N_data - sum(γ[support_set_mask])) / sum(abs2, Y - Φ[:, support_set_mask] * θₘₚ[support_set_mask])

        verbose && println("Number of regressors on $(n) iteration: $(sum(support_set_mask .== true))")
    end

    model.θ[support_set_mask] = θₘₚ[support_set_mask]

    verbose && println("Training completed. Total number of regressors in sparse model: $(sum(model.θ .!= 0 + 0im))")

    isempty(filepath) || save_model(model, filepath)

    return nothing
end


function estimate_PA!(model::GL_model, algorithm::RVM_BesselK_training, dataset::dataset_DPD, verbose::Bool = false, filepath::String = "")
    algorithm.N > model.N_p && throw(DomainError(algorithm.N, "Number of iterations should not exceed total count: $(model.N_p)."))

    # Parameters initialization
    ϵ₀ = algorithm.ϵ₀
    ϵ = algorithm.ϵ
    η = algorithm.η
    N = algorithm.N
    N_data = dataset.d_size
    Y = deepcopy(dataset.target)

    if ϵ == 1.0 && η == 0.0
        prior = "uniform"
    elseif ϵ == 1.0 && η > 0.0
        prior = "laplace"
    elseif ϵ == 0.0 && η == 0.0
        prior = "jeffreys"
    else
        throw(DomainError("Prior probability scenario for certain parameters ϵ and η is not implemented."))
    end

    θ = zeros(eltype(dataset.input), model.N_p)
    γ = zeros(Float64, model.N_p)

    Φ = compute_measure_matrix(model, dataset.input)
    β = 1e3 / (real(sum(Y ⋅ Y)) / N_data - abs2(sum(Y) / N_data))

    ΦᴴΦ = real(diag(adjoint(Φ) * Φ))
    Φᴴy = adjoint(Φ) * Y
    s₀ = β * ΦᴴΦ
    q₀ = β * Φᴴy

    support_set_mask = zeros(Bool, model.N_p)
    likelihood_info = Float64[]

    idx = argmax(abs2.(q₀) ./ s₀)

    support_set_mask[idx] = true

    γ[support_set_mask] = compute_γ(s₀[[idx]], abs2.(q₀[[idx]]), η, prior)

    Σ = 1 / (β * adjoint(Φ[:, idx]) * Φ[:, idx] + 1 / γ[idx])
    θ[idx] = β * Σ * adjoint(Φ[:, idx]) * Y
    Σ = cat([Σ]; dims = 2)

    for n ∈ 1: N
        Φ_buf = adjoint(Φ) * Φ[:, support_set_mask]

        Sᵢ = β * ΦᴴΦ - β * β * real(diag(Φ_buf * Σ * adjoint(Φ_buf)))
        Qᵢ = β * Φᴴy - β * β * Φ_buf * Σ * adjoint(Φ[:, support_set_mask]) * Y

        sᵢ = Sᵢ ./ (1 .- γ .* Sᵢ)
        qᵢ = Qᵢ ./ (1 .- γ .* Sᵢ)

        # ML growth
        ΔL = -Inf * ones(Float64, model.N_p)
        γ_b = zeros(Float64, model.N_p)

        if prior == "uniform"
            idx_mask = (abs2.(qᵢ) - sᵢ) .> 0.0
        elseif prior == "laplace"
            idx_mask = (abs2.(qᵢ) - sᵢ) .> η
        else
            idx_mask = (0.1715728752538097 * abs2.(qᵢ) - sᵢ) .> 0.0
        end

        # Indices for re-estimation
        idx_rees = idx_mask .& support_set_mask

        if true ∈ idx_rees
            γ_b[idx_rees] = compute_γ(sᵢ[idx_rees], abs2.(qᵢ[idx_rees]), η, prior)

            ΔL[idx_rees] = compute_BesselK_likelihood(γ_b[idx_rees], sᵢ[idx_rees], abs2.(qᵢ[idx_rees]), ϵ, η) - compute_BesselK_likelihood(γ[idx_rees], sᵢ[idx_rees], abs2.(qᵢ[idx_rees]), ϵ, η)
        end

        # Indices for adding
        idx_add = idx_mask .& .!support_set_mask

        if true ∈ idx_add
            γ_b[idx_add] = compute_γ(sᵢ[idx_add], abs2.(qᵢ[idx_add]), η, prior)

            ΔL[idx_add] = compute_BesselK_likelihood(γ_b[idx_add], sᵢ[idx_add], abs2.(qᵢ[idx_add]), ϵ, η)
        end

        # Indices for deleting
        idx_del = .!idx_mask .& support_set_mask

        if true ∈ idx_del
            ΔL[idx_del] = abs.(compute_BesselK_likelihood(γ[idx_del], sᵢ[idx_del], abs2.(qᵢ[idx_del]), ϵ, η))
        end

        # Termination checking
        if isempty(idx_rees) && isempty(idx_add) && isempty(idx_del)
            verbose && println("List of candidates is empty!")
            break
        end

        # Find maximum ML growth
        ΔL_max, ΔL_idx = maximum(ΔL), argmax(ΔL)
        append!(likelihood_info, ΔL_max)
        γ[ΔL_idx] = γ_b[ΔL_idx]

        if verbose
            if ΔL_idx ∈ findall(>(0), idx_add)
                parameters = extract_regressor(model, ΔL_idx)
                verbose_text = "adding ( "

                for i ∈ keys(parameters)
                    verbose_text = verbose_text * string(i) * " = " * string(parameters[i]) * " "
                end
                verbose_text *= ")"
            elseif ΔL_idx ∈ findall(>(0), idx_rees)
                verbose_text = "re-estimation"
            else
                verbose_text = "deleting"
            end

            println("ΔL on $(n) iteration: $(@sprintf("%.2f", ΔL_max)) ($(verbose_text))")
        end

        # ML growth checking
        if n > 1 && abs(likelihood_info[n] - likelihood_info[n - 1]) < abs(likelihood_info[n] - likelihood_info[1]) * ϵ₀
            verbose && println("Marginal Likelihood growth is negligible!")
            break
        end

        if ΔL_idx ∈ findall(>(0), idx_del)
            support_set_mask[ΔL_idx] = false
        else
            support_set_mask[ΔL_idx] = true
        end

        _, U = cholesky(Hermitian(β * adjoint(Φ[:, support_set_mask]) * Φ[:, support_set_mask], :U) + diagm(1 ./ γ[support_set_mask]))
        U_inv = inv(U)
        Σ = U_inv * adjoint(U_inv)
        θ[support_set_mask] = β * Σ * adjoint(Φ[:, support_set_mask]) * Y

        #= β = N_data / (sum(abs2, Y - Φ[:, support_set_mask] * θ[support_set_mask]) + real(tr(adjoint(Φ[:, support_set_mask]) * Φ[:, support_set_mask] * Σ))) =#
    end

    model.θ[support_set_mask] = θ[support_set_mask]

    verbose && println("Training completed. Total number of regressors in sparse model: $(sum(model.θ .!= 0 + 0im))")

    isempty(filepath) || save_model(model, filepath)

    return nothing
end


function compute_measure_matrix(model::model_GMP, input::Array{Complex{T}, 1}, n::V = 0) where {T <: Real, V <: Integer}
    N = size(input)[1]
    n_idx = n == 0 ? collect(V, 1: N) : collect(V, n: n)
    n_idx_size = size(n_idx)[1]

    Φ = hcat(reshape(map(arg -> basis_f(model, input, N, arg[1], arg[2]...), Iterators.product(n_idx, model.envelope_idx)), (n_idx_size, :)),
             reshape(map(arg -> basis_f(model, input, N, arg[1], arg[2]...), Iterators.product(n_idx, model.lagging_idx)), (n_idx_size, :)),
             reshape(map(arg -> basis_f(model, input, N, arg[1], arg[2]...), Iterators.product(n_idx, model.leading_idx)), (n_idx_size, :)))

    return n_idx_size == 1 ? Φ[1, :] : Φ
end


function compute_measure_matrix(model::model_DVR, input::Array{Complex{T}, 1}, n::V = 0) where {T <: Real, V <: Integer}
    N = size(input)[1]
    n_idx = n == 0 ? collect(V, 1: N) : collect(V, n: n)
    n_idx_size = size(n_idx)[1]

    x_input = map(arg -> arg[1] <= arg[2] ? Complex{T}(0) : input[arg[1] - arg[2]], Iterators.product(n_idx, model.array_idx_0))
    x_input_abs = abs.(x_input)
    x_input_arg = angle.(x_input)

    summand_23 = map(arg -> abs(x_input_abs[arg[1], arg[2][1] + 1] - model.β[arg[2][2]]) * x_input_arg[arg[1], arg[2][1] + 1], Iterators.product(n_idx, model.array_idx_1))
    summand_45 = map(arg -> abs(x_input_abs[arg[1], arg[2][1] + 1] - model.β[arg[2][2]]), Iterators.product(n_idx, model.array_idx_2))
    summand_6  = map(arg -> abs(x_input_abs[arg[1], 1] - model.β[arg[2][2]]) * x_input[arg[1], arg[2][1] + 1], Iterators.product(n_idx, model.array_idx_2))

    Φ = hcat(x_input,
             reshape(summand_23, (n_idx_size, :)),
             reshape(summand_23, (n_idx_size, :)) .* abs.(input),
             reshape(summand_45, (n_idx_size, :)) .* input,
             reshape(summand_45 .* x_input[:, 2: end], (n_idx_size, :)),
             reshape(summand_6, (n_idx_size, :)))

    return n_idx_size == 1 ? Φ[1, :] : Φ
end


function compute_measure_matrix(model::model_DDR, input::Array{Complex{T}, 1}, n::V = 0) where {T <: Real, V <: Integer}
    N = size(input)[1]
    n_idx = n == 0 ? collect(V, 1: N) : collect(V, n: n)
    n_idx_size = size(n_idx)[1]

    x_input = map(arg -> arg[1] <= arg[2] ? Complex{T}(0) : input[arg[1] - arg[2]], Iterators.product(n_idx, collect(V, 0: model.M - 1)))
    x_input_abs2 = abs2.(input)

    Φ = hcat(x_input[:, 2: end],
             reshape(map(arg -> x_input[arg[1], 1] * x_input_abs2[arg[1]] ^ arg[2], Iterators.product(n_idx, collect(V, 0: model.P))), (n_idx_size, :)),
             reshape(map(arg -> x_input_abs2[arg[1]] ^ arg[2][1] * x_input[arg[1], arg[2][2]], Iterators.product(n_idx, model.array_idx_0)), (n_idx_size, :)),
             reshape(map(arg -> x_input_abs2[arg[1]] ^ (arg[2][1] - 1) * x_input[arg[1], 1] * x_input[arg[1], 1] * conj(x_input[arg[1], arg[2][2]]), Iterators.product(n_idx, model.array_idx_0)), (n_idx_size, :)),
             reshape(map(arg -> x_input_abs2[arg[1]] ^ arg[2][1] * conj(x_input[arg[1], 1]) * x_input[arg[1], arg[2][2]] * x_input[arg[1], arg[2][3]], Iterators.product(n_idx, model.array_idx_1)), (n_idx_size, :)),
             reshape(map(arg -> x_input_abs2[arg[1]] ^ arg[2][1] * x_input[arg[1], 1] * x_input[arg[1], arg[2][2]] * conj(x_input[arg[1], arg[2][3]]), Iterators.product(n_idx, model.array_idx_1)), (n_idx_size, :)),
             reshape(map(arg -> x_input_abs2[arg[1]] ^ arg[2][1] * x_input[arg[1], 1] * conj(x_input[arg[1], arg[2][2]]) * conj(x_input[arg[1], arg[2][3]]), Iterators.product(n_idx, model.array_idx_2)), (n_idx_size, :)))

    return n_idx_size == 1 ? Φ[1, :] : Φ
end


function compute_derivative_idx(model::model_GMP)
    type_idx = typeof(model.L_a)
    
    input_buffer_idx = collect(type_idx, -model.L: model.M_c)

    envelope_derivative_idx = map(x -> x[1] == x[2] ? (x[1: 2]..., type_idx(0), x[3]) : (0, 0, 0, -1), Iterators.product(input_buffer_idx, -collect(type_idx, 0: model.L_a - 1), collect(type_idx, 0: model.K_a - 1)) |> collect)
    lagging_derivative_idx  = map(x -> (x[1] == x[2] || x[1] == x[2] + x[3]) ? x : (0, 0, 0, -1), Iterators.product(input_buffer_idx, -collect(type_idx, 0: model.L_b - 1), -collect(type_idx, 1: model.M_b), collect(type_idx, 1: model.K_b)) |> collect)
    leading_derivative_idx  = map(x -> (x[1] == x[2] || x[1] == x[2] + x[3]) ? x : (0, 0, 0, -1), Iterators.product(input_buffer_idx, -collect(type_idx, 0: model.L_c - 1), collect(type_idx, 1: model.M_c), collect(type_idx, 1: model.K_c)) |> collect)

    ∇Φ = hcat(reshape(envelope_derivative_idx, (length(input_buffer_idx), :)), reshape(lagging_derivative_idx, (length(input_buffer_idx), :)), reshape(leading_derivative_idx, (length(input_buffer_idx), :)))
    ∇Φ_idx = findall(x -> x[end] != -1, ∇Φ)
    ∇Φ_delays = ∇Φ[∇Φ_idx]

    return ∇Φ_delays, ∇Φ_idx
end


function basis_f(model::model_GMP, input::Array{Complex{T}, 1}, N::Integer, n::V, l::V, k::V, m::V = V(0)) where {T <: Real, V <: Integer}
    return n > l && n > l - m && n <= l - m + N ? input[n - l] * abs(input[n - l + m]) ^ k : Complex{T}(0)
end


function basis_fˈ(model::model_GMP, input::Array{Complex{T}, 1}, N::Integer, n_idx::Integer, n::V, l::V, m::V, k::V) where {T <: Real, V <: Integer}
    if n_idx > -l && n_idx > -l - m && n_idx <= -l - m + N
        if m == 0
            return Complex{T}((k * 0.5 + 1.0) * abs(input[n_idx + l]) ^ k)
        else
            if n == l
                return Complex{T}(abs(input[n_idx + l + m]) ^ k)
            elseif abs(input[n_idx + l + m]) != 0.0
                return k * 0.5 * input[n_idx + l] * conj(input[n_idx + l + m]) * abs(input[n_idx + l + m]) ^ (k - 2)
            else
                return Complex{T}(0)
            end
        end
    else
        return Complex{T}(0)
    end
end


function basis_fˈ⃰(model::model_GMP, input::Array{Complex{T}, 1}, N::Integer, n_idx::Integer, n::V, l::V, m::V, k::V) where {T <: Real, V <: Integer}
    if n_idx > -l && n_idx > -l - m && n_idx <= -l - m + N
        if m == 0 && abs(input[n_idx + l]) != 0.0
            return k * 0.5 * input[n_idx + l] * input[n_idx + l] * abs(input[n_idx + l]) ^ (k - 2)
        elseif abs(input[n_idx + l + m]) != 0.0
            return k * 0.5 * input[n_idx + l] * input[n_idx + l + m] * abs(input[n_idx + l + m]) ^ (k - 2)
        else
            return Complex{T}(0)
        end
    else
        return Complex{T}(0)
    end
end


function compute_model_output(model::GL_model, dataset::dataset_DPD, n::V = 0) where V <: Integer
    input = dataset.input
    Φ = compute_measure_matrix(model, input, n)

    return ndims(Φ) == 1 ? conj(Φ) ⋅ model.θ : Φ * model.θ
end


function compute_model_output(model::model_Wiener_atan, dataset::dataset_DPD)
    input = dataset.input

    h   = FIRFilter(model.h)
    θₐ  = model.θₐ
    θᵣ  = model.θᵣ

    # Input data normalizing
    input = input / maximum(abs.(input)) * model.scale

    filtered_input = filt(h, input)

    n = length(θₐ)
    input_abs = abs.(filtered_input)
    input_arg = angle.(filtered_input)

    output = zero(filtered_input)
    for i ∈ 1: n
        output += θₐ[i] * atan.(θᵣ[i] * input_abs)
    end
    output = output .* exp.(im * input_arg)

    return output
end


function compute_model_output(model::model_WH_atan, dataset::dataset_DPD)
    input = dataset.input

    hᵢ  = Biquad(model.hᵢ[1]..., model.hᵢ[2]...)
    hₒ  = Biquad(model.hₒ[1]..., model.hₒ[2]...)
    θₐ  = model.θₐ
    θᵣ  = model.θᵣ

    # Input data normalizing
    input = input / maximum(abs.(input)) * model.scale

    filtered_input = filt(hᵢ, input)

    n = length(θₐ)
    input_abs = abs.(filtered_input)
    input_arg = angle.(filtered_input)

    output = zero(filtered_input)
    for i ∈ 1: n
        output += θₐ[i] * atan.(θᵣ[i] * input_abs)
    end
    output = output .* exp.(im * input_arg)

    filtered_output = filt(hₒ, output)

    return filtered_output
end


function compute_model_output(model::model_WH_poly, dataset::dataset_DPD)
    input = dataset.input

    hᵢ = Biquad(model.hᵢ[1]..., model.hᵢ[2]...)
    hₒ = Biquad(model.hₒ[1]..., model.hₒ[2]...)
    θ  = model.θ

    # Input data normalizing
    input = input / maximum(abs.(input)) * model.scale

    filtered_input = filt(hᵢ, input)

    n = length(θ)
    output = zero(filtered_input)
    for i ∈ 1: n
        output += θ[i] * filtered_input .* abs2.(filtered_input) .^ (i - 1)
    end
    
    filtered_output = filt(hₒ, output)

    return filtered_output
end


function compute_pseudoinverse(Φ::Array{Complex{T}, 2}, ΦᴴΦ⁻::Array{Complex{T}, 2}, support_set::Array{Int64, 1}, is_fast::Bool) where T <: Real
    if is_fast
        idx = support_set[end]
        idx_comp = support_set[1: end - 1]

        p = adjoint(Φ[:, idx]) * Φ[:, idx_comp]

        γ = ΦᴴΦ⁻ * adjoint(p)
        σ = p * ΦᴴΦ⁻
        ρ = 1 / (Φ[:, idx] ⋅ Φ[:, idx] - adjoint(p) ⋅ γ)

        ΦᴴΦ⁻ = vcat(hcat(ΦᴴΦ⁻ .+ γ * σ * ρ, -γ * ρ), hcat(-σ * ρ, ρ))
        Φ⁺ = ΦᴴΦ⁻ * adjoint(Φ[:, support_set])
    else
        Φ⁺ = pinv(Φ[:, support_set])
    end

    return Φ⁺, ΦᴴΦ⁻
end


function compute_BesselK_likelihood(γ::Array{T, 1}, sᵢ::Array{T, 1}, qᵢ²::Array{T, 1}, ϵ::T, η::T) where T <: AbstractFloat
    return -log.(abs.(1.0 .+ γ .* sᵢ)) + qᵢ² ./ (1.0 ./ γ + sᵢ) + (ϵ - 1.0) * log.(γ) - η * γ
end


function compute_γ(sᵢ::Array{T, 1}, qᵢ²::Array{T, 1}, η::T, prior::String) where T <: AbstractFloat
    if prior == "uniform"
        return (qᵢ² - sᵢ) ./ (sᵢ .* sᵢ)
    elseif prior == "laplace"
        return (-2.0 * η ./ sᵢ .- 1.0 .+ sqrt.(1.0 .+ 4.0 * η * qᵢ² ./ (sᵢ .* sᵢ))) / (2.0 * η)
    elseif prior == "jeffreys"
        buf = 3.0 * sᵢ - qᵢ²
        return (-buf + sqrt.(buf .* buf - 8.0 * sᵢ .* sᵢ)) ./ (4.0 * sᵢ .* sᵢ)
    else
        return nothing
    end
end