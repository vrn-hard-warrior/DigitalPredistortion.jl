# DPD learning architectures.

"""
    Comment
"""
abstract type base_architecture end
abstract type ILC <: base_architecture end            # Iterative Learning Control algorithm supertype


struct Gain_based_ILC{T <: AbstractFloat, V <: Integer} <: ILC
    ϵ::T
    N_it::V

    function Gain_based_ILC{T, V}(ϵ::T, N_it::V) where {T <: AbstractFloat, V <: Integer}
        ϵ > 0.0 || throw(DomainError(ϵ, "Stopping criterion parameter ϵ must be greater than 0."))
        N_it > 0 || throw(DomainError(N_it, "Number of iterations must be greater than 0."))

        return new{T, V}(ϵ, N_it)
    end
end

# Outer constructors
Gain_based_ILC(ϵ::T, N_it::V) where {T <: AbstractFloat, V <: Integer} = Gain_based_ILC{T, V}(ϵ, N_it)
Gain_based_ILC(N_it::V) where V <: Integer = Gain_based_ILC{Float64, V}(1e-4, N_it)


struct Linear_ILC{T <: AbstractFloat, V <: Integer} <: ILC
    ϵ::T
    γ::T
    N_it::V

    function Linear_ILC{T, V}(ϵ::T, γ::T, N_it::V) where {T <: AbstractFloat, V <: Integer}
        ϵ > 0.0 || throw(DomainError(ϵ, "Stopping criterion parameter ϵ must be greater than 0."))
        γ > 0.0 || throw(DomainError(γ, "Learning gain parameter γ must be greater than 0."))
        N_it > 0 || throw(DomainError(N_it, "Number of iterations must be greater than 0."))

        return new{T, V}(ϵ, γ, N_it)
    end
end

# Outer constructors
Linear_ILC(ϵ::T, γ::T, N_it::V) where {T <: AbstractFloat, V <: Integer} = Linear_ILC{T, V}(ϵ, γ, N_it)
Linear_ILC(γ::T, N_it::V) where {T <: AbstractFloat, V <: Integer} = Linear_ILC{T, V}(1e-4, γ, N_it)


function estimate_PA_input(model::base_model, algorithm::Gain_based_ILC, dataset::dataset_DPD, verbose::Bool = false)
    dataset_buf = deepcopy(dataset)
    input = deepcopy(dataset_buf.input)
    input_n = deepcopy(input)
    N = algorithm.N_it
    ϵ = algorithm.ϵ
    gain = dataset_buf.gain

    NN_flag = model isa NN_model
    target  = NN_flag ? input[round(Int64, model.seq_len * 0.5) + 1: end - round(Int64, model.seq_len * 0.5)] : deepcopy(input)

    verbose && begin error = zeros(Float64, N); data_size = length(input) end

    for n ∈ 1: N
        output = compute_model_output(model, dataset_buf)

        error_n = target - output / gain

        verbose && (error[n] = real(error_n ⋅ error_n) / data_size)

        if NN_flag
            G = Diagonal(input[round(Int64, model.seq_len * 0.5) + 1: end - round(Int64, model.seq_len * 0.5)] ./ output)
        else
            G = Diagonal(input ./ output)
        end
        input += G * error_n

        dataset_buf.input = input

        0.0 < norm(input_n - input) < ϵ && break
        input_n = deepcopy(input)

        verbose && println("Error on $(n) it: $(@sprintf("%.10f", error[n]))")
    end

    return dataset_DPD(target, dataset_buf.input, dataset_buf.metadata)
end


function estimate_PA_input(model::base_model, algorithm::Linear_ILC, dataset::dataset_DPD, verbose::Bool = false)
    dataset_buf = deepcopy(dataset)
    input = deepcopy(dataset_buf.input)
    input_n = deepcopy(input)
    N = algorithm.N_it
    γ = algorithm.γ
    ϵ = algorithm.ϵ
    gain = dataset_buf.gain

    NN_flag = model isa NN_model
    target  = NN_flag ? input[round(Int64, model.seq_len * 0.5) + 1: end - round(Int64, model.seq_len * 0.5)] : deepcopy(input)

    verbose && begin error = zeros(Float64, N); data_size = length(input) end

    for n ∈ 1: N
        output  = compute_model_output(model, dataset_buf)

        error_n = target - output / gain

        verbose && (error[n] = real(error_n ⋅ error_n) / data_size)

        if NN_flag
            input[round(Int64, model.seq_len * 0.5) + 1: end - round(Int64, model.seq_len * 0.5)] += γ * error_n
        else
            input += γ * error_n
        end

        dataset_buf.input = input

        0.0 < norm(input_n - input) < ϵ && break
        input_n = deepcopy(input)

        verbose && println("Error on $(n) it: $(@sprintf("%.10f", error[n]))")
    end

    return dataset_DPD(target, NN_flag ? dataset_buf.input[round(Int64, model.seq_len * 0.5) + 1: end - round(Int64, model.seq_len * 0.5)] : dataset_buf.input, dataset_buf.metadata)
end


function estimate_DPD!(model::base_model, algorithm::base_algorithm, dataset::dataset_DPD, verbose::Bool = false)
    _ = estimate_PA!(model, algorithm, dataset, verbose)

    return nothing
end


function compute_TX_output(DPD_model::base_model, PA_model::base_model, dataset::dataset_DPD, SNR::AbstractFloat = 100.0)
    DPD_output = compute_model_output(DPD_model, dataset)

    dataset = dataset_DPD(DPD_output, zero(DPD_output), dataset.metadata)
    PA_output = compute_model_output(PA_model, dataset)

    data_size = length(PA_output)
    signal_var = real(PA_output ⋅ PA_output) / data_size
    noise_var = noise_generator(signal_var, dataset.metadata["Description"]["fs"], dataset.metadata["Description"]["bw"], SNR)
    noise = noise_var * randn(eltype(PA_output), data_size)

    PA_output += noise

    return PA_output
end


function DLA!(DPD_model::model_GMP, PA_model::GL_model, algorithm::LMS_training, dataset::dataset_DPD, verbose::Bool = false)
    # Parameters initialization
    θ_DPD = deepcopy(DPD_model.θ)
    N_epochs = algorithm.N_epochs
    batch_size = algorithm.batch_size
    μ = algorithm.μ
    ϵ = algorithm.ϵ
    τ = DPD_model.M_c
    Τ = PA_model.L + PA_model.M_c + 1

    gain = dataset.gain

    dtype = eltype(dataset.input)
    N_batches = floor(Int64, length(dataset.input) / batch_size)
    idx = reshape(collect(1: N_batches * batch_size), (batch_size, N_batches))

    input = reshape(dataset.input[1: N_batches * batch_size], batch_size, N_batches)

    derivative_delays, derivative_idx = compute_derivative_idx(PA_model)

    verbose && (error = zeros(Float64, N_epochs, N_batches))
    DPD_model.θ[1] = dtype(1 + 0im)

    for n ∈ 1: N_epochs
        output_DPD = zeros(dtype, N_batches * batch_size + τ)
        output_PA  = zeros(dtype, N_batches * batch_size)

        for b ∈ 1: N_batches
            Φ_DPD = compute_measure_matrix(DPD_model, input[:, b])

            output_DPD[idx[:, b] .+ τ] = Φ_DPD * DPD_model.θ

            output_PA[idx[:, b]] = compute_model_output(PA_model, dataset_DPD(output_DPD[idx[:, b]]))

            output_PA[idx[:, b]] /= gain

            error_b = vcat(zeros(dtype, τ), input[1: end - τ, b]) - output_PA[idx[:, b]]

            verbose && (error[n, b] = real(error_b ⋅ error_b) / batch_size)

            # Compute derivatives
            ∇J = zeros(dtype, DPD_model.N_p)
            ∇Φ_PA = zeros(dtype, Τ, DPD_model.N_p)
            ∇Φ_PA⃰ = zeros(dtype, Τ, DPD_model.N_p)
            input_buffer = zeros(dtype, DPD_model.N_p, Τ)

            output_PA_batch = output_PA[idx[:, b]]
            for i ∈ 1: batch_size
                input_buffer[:, end] = Φ_DPD[i, :]

                ∇Φ_PA[derivative_idx]  = map(arg -> basis_fˈ(PA_model, output_PA_batch, batch_size, i, arg...), derivative_delays)
                ∇Φ_PA⃰[derivative_idx] = map(arg -> basis_fˈ⃰(PA_model, output_PA_batch, batch_size, i, arg...), derivative_delays)
                ∇J += conj(input_buffer) * (conj(error_b[i]) * ∇Φ_PA⃰ * PA_model.θ + error_b[i] * conj(∇Φ_PA * PA_model.θ))

                input_buffer = circshift(input_buffer, (0, -1))
            end

            DPD_model.θ += μ * ∇J / batch_size

            0.0 < norm(θ_DPD - DPD_model.θ) < ϵ && break
            θ_DPD = deepcopy(DPD_model.θ)
        end

        verbose && println("Error on $(n) epoch: $(@sprintf("%.10f", sum(error[n, :]) / N_batches))")
    end

    return (verbose ? error : nothing)
end


function ILA!(DPD_model::model_GMP, PA_model::GL_model, algorithm::LMS_training, dataset::dataset_DPD, SNR::AbstractFloat = 100.0, verbose::Bool = false)
    # Parameters initialization
    θ_DPD = deepcopy(DPD_model.θ)
    N_epochs = algorithm.N_epochs
    batch_size = algorithm.batch_size
    μ = algorithm.μ
    ϵ = algorithm.ϵ
    τ = DPD_model.M_c
    Τ = 2 * τ

    gain = dataset.gain

    dtype = eltype(dataset.input)
    N_batches = floor(Int64, length(dataset.input) / batch_size)
    idx = reshape(collect(1: N_batches * batch_size), (batch_size, N_batches))

    input = reshape(dataset.input[1: N_batches * batch_size], batch_size, N_batches)
    signal_var = real(dataset.target ⋅ dataset.target) / length(dataset.target)

    # Noise generator
    noise_var = noise_generator(signal_var, dataset.metadata["Description"]["fs"], dataset.metadata["Description"]["bw"], SNR)
    noise = noise_var * randn(dtype, N_epochs, N_batches, batch_size)

    verbose && (error = zeros(Float64, N_epochs, N_batches))

    DPD_model.θ[1] = dtype(1 + 0im)

    for n ∈ 1: N_epochs
        output_DPD_target = zeros(dtype, N_batches * batch_size + Τ)
        output_PA = zeros(dtype, N_batches * batch_size + τ)

        for b ∈ 1: N_batches
            output_DPD_target[idx[:, b] .+ Τ] = compute_model_output(DPD_model, dataset_DPD(input[:, b]))

            output_PA[idx[:, b] .+ τ] = compute_model_output(PA_model, dataset_DPD(output_DPD_target[idx[:, b] .+ τ]))

            output_PA[idx[:, b] .+ τ] += noise[n, b, :]

            output_PA[idx[:, b] .+ τ] /= gain
            
            Φ = compute_measure_matrix(DPD_model, output_PA[idx[:, b]])

            output_DPD = Φ * DPD_model.θ

            error_b = output_DPD_target[idx[:, b]] - output_DPD

            verbose && (error[n, b] = real(error_b ⋅ error_b) / batch_size)

            DPD_model.θ += μ * adjoint(Φ) * error_b / batch_size

            0.0 < norm(θ_DPD - DPD_model.θ) < ϵ && break
            θ_DPD = deepcopy(DPD_model.θ)
        end

        verbose && println("Error on $(n) epoch: $(@sprintf("%.10f", sum(error[n, :]) / N_batches))")
    end

    return (verbose ? error : nothing)
end


function ILC!(DPD_model::base_model, PA_model::base_model, algorithm_ILC::ILC, algorithm_DPD::base_algorithm, dataset::dataset_DPD, verbose::Bool = false)
    # Optimal PA input generation
    verbose && println("PA optimal input generation:")
    DPD_dataset = estimate_PA_input(PA_model, algorithm_ILC, dataset, verbose)

    # DPD parameters extraction
    verbose && println("\nDPD training:")
    estimate_DPD!(DPD_model, algorithm_DPD, DPD_dataset, verbose)

    return DPD_dataset
end


function noise_generator(signal_var::AbstractFloat, fs::T, bw::T, SNR::T) where T <: AbstractFloat
    SNR_ln = 10.0 ^ (SNR / 10.0)

    noise_var = sqrt(signal_var / SNR_ln * (fs / bw))

    return noise_var
end