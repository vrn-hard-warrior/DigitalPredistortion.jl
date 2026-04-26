# File with basic models of Digital Predistorters (DPD) and Power Amplifiers (PA).

"""
    Comment
"""
abstract type base_model end

abstract type GL_model    <: base_model end      # Generalized Linear models
abstract type Block_model <: base_model end      # Block-oriented models

abstract type NN_model <: base_model end         # Neural Network based models


mutable struct model_GMP{T <: Integer, V <: Real} <: GL_model
    # Aligned signal and envelope parameters
    const L_a::T
    const K_a::T

    # Signal and lagging envelope parameters
    const L_b::T
    const K_b::T
    const M_b::T

    # Signal and leading envelope parameters
    const L_c::T
    const K_c::T
    const M_c::T

    const N_p::T                  # total number of basis functions
    θ::Array{Complex{V}, 1}       # model coefficients
    L::T                          # memory depth

    # Arrays of indices
    envelope_idx::Array{Tuple{T, T}, 2}
    lagging_idx::Array{Tuple{T, T, T}, 3}
    leading_idx::Array{Tuple{T, T, T}, 3}

    function model_GMP{T, V}(L_a::T, K_a::T, L_b::T, K_b::T, M_b::T, L_c::T, K_c::T, M_c::T, θ::Array{Complex{V}, 1}) where {T <: Integer, V <: Real}
        bad_args = filter(x -> x < 1, [L_a, K_a, L_b, K_b, M_b, L_c, K_c, M_c])

        isempty(bad_args) || throw(DomainError(bad_args, "GMP model hyperparameter values should be no less than 1."))

        N = L_a * K_a + L_b * K_b * M_b + L_c * K_c * M_c

        length(θ) != N && throw(ArgumentError("The size of θ should be consistent with number of parameters N = $N."))

        L = max(L_a, L_b + M_b, L_c - 1) - 1

        envelope_idx = Iterators.product(collect(T, 0: L_a - 1), collect(T, 0: K_a - 1)) |> collect
        lagging_idx  = Iterators.product(collect(T, 0: L_b - 1), collect(T, 1: K_b), -collect(T, 1: M_b)) |> collect
        leading_idx  = Iterators.product(collect(T, 0: L_c - 1), collect(T, 1: K_c), collect(T, 1: M_c)) |> collect
        
        return new{T, V}(L_a, K_a, L_b, K_b, M_b, L_c, K_c, M_c, N, θ, L, envelope_idx, lagging_idx, leading_idx)
    end
end

# Outer constructors
model_GMP(L_a::T, K_a::T, L_b::T, K_b::T, M_b::T, L_c::T, K_c::T, M_c::T, θ::Array{Complex{V}, 1}) where {T <: Integer, V <: Real} = model_GMP{T, V}(L_a, K_a, L_b, K_b, M_b, L_c, K_c, M_c, θ)
model_GMP(θ::Array{Complex{V}, 1}; L_a::T, K_a::T, L_b::T, K_b::T, M_b::T, L_c::T, K_c::T, M_c::T) where {T <: Integer, V <: Real} = model_GMP{T, V}(L_a, K_a, L_b, K_b, M_b, L_c, K_c, M_c, θ)
model_GMP(L_a::T, K_a::T, L_b::T, K_b::T, M_b::T, L_c::T, K_c::T, M_c::T) where T <: Integer = model_GMP{T, Float64}(L_a, K_a, L_b, K_b, M_b, L_c, K_c, M_c, zeros(Complex{Float64}, L_a * K_a + L_b * K_b * M_b + L_c * K_c * M_c))


mutable struct model_DVR{T <: Integer, V <: Real} <: GL_model
    # Options
    M::T                          # memory depth
    K::T                          # partition size

    const N_p::T                  # total number of basis functions
    θ::Array{Complex{V}, 1}       # model coefficients
    β::Array{V, 1}                # partition

    # Arrays of indices
    array_idx_0::Array{T, 1}
    array_idx_1::Array{Tuple{T, T}, 2}
    array_idx_2::Array{Tuple{T, T}, 2}

    function model_DVR{T, V}(M::T, K::T, θ::Array{Complex{V}, 1}, β::Array{V, 1}) where {T <: Integer, V <: Real}
        bad_args = filter(x -> x < 1, [M, K])

        isempty(bad_args) || throw(DomainError(bad_args, "DVR model hyperparameter values should be no less than 1."))

        N = M + 1 + (M + 1) * K * 2 + M * K * 3

        length(θ) != N && throw(ArgumentError("The size of θ should be consistent with number of parameters N = $N."))
        length(β) != K && throw(ArgumentError("Partition size should be equal to K = $K."))

        array_idx_0 = collect(T, 0: M)
        array_idx_1 = Iterators.product(collect(T, 0: M), collect(T, 1: K)) |> collect
        array_idx_2 = Iterators.product(collect(T, 1: M), collect(T, 1: K)) |> collect

        return new{T, V}(M, K, N, θ, β, array_idx_0, array_idx_1, array_idx_2)
    end
end

# Outer constructors
model_DVR(M::T, K::T, θ::Array{Complex{V}, 1}, β::Array{V, 1}) where {T <: Integer, V <: Real} = model_DVR{T, V}(M, K, θ, β)
model_DVR(θ::Array{Complex{V}, 1}; M::T, K::T, β::Array{V, 1}) where {T <: Integer, V <: Real} = model_DVR{T, V}(M, K, θ, β)
model_DVR(M::T, K::T, β::Array{V, 1}) where {T <: Integer, V <: Real} = model_DVR{T, V}(M, K, zeros(Complex{V}, M + 1 + (M + 1) * K * 2 + M * K * 3), β)
model_DVR(M::T, K::T, θ::Array{Complex{V}, 1}) where {T <: Integer, V <: Real} = model_DVR{T, V}(M, K, θ, collect(V, 1: K) / K)
model_DVR(M::T, K::T) where T <: Integer = model_DVR{T, Float64}(M, K, zeros(Complex{Float64}, M + 1 + (M + 1) * K * 2 + M * K * 3), collect(Float64, 1: K) / K)


mutable struct model_DDR{T <: Integer, V <: Real} <: GL_model
    P::T                          # Static nonlinearity order
    M::T                          # Dynamic memory effects order

    const N_p::T                  # Total number of parameters
    θ::Array{Complex{V}, 1}       # Model coefficients

    # Arrays of indices
    array_idx_0::Array{Tuple{T, T}, 2}
    array_idx_1::Array{Tuple{T, T, T}, 1}
    array_idx_2::Array{Tuple{T, T, T}, 1}

    function model_DDR{T, V}(P::T, M::T, θ::Array{Complex{V}, 1}) where {T <: Integer, V <: Real}
        P = ceil(T, (P - 1) * 0.5)
        bad_args = filter(x -> x < 1, [P, M])

        isempty(bad_args) || throw(DomainError(bad_args, "DDR model hyperparameter values should be no less than 1."))

        N = P + 1 + (2 * P + 1) * (M - 1) + (3 * P - 1) * round(T, (M - 1) * M / 2)

        array_idx_0 = Iterators.product(collect(T, 1: P), collect(T, 2: M)) |> collect
        array_idx_1_buf = Iterators.product(collect(T, 0: P - 1), collect(T, 1: M - 1), collect(T, 1: M - 1)) |> collect |> vec
        array_idx_2_buf = Iterators.product(collect(T, 1: P - 1), collect(T, 1: M - 1), collect(T, 1: M - 1)) |> collect |> vec

        array_idx_1 = filter(e -> e[3] >= e[2], array_idx_1_buf)
        array_idx_2 = filter(e -> e[3] >= e[2], array_idx_2_buf)

        return new{T, V}(P, M, N, θ, array_idx_0, array_idx_1, array_idx_2)
    end
end

# Outer constructors
model_DDR(P::T, M::T, θ::Array{Complex{V}, 1}) where {T <: Integer, V <: Real} = model_DDR{T, V}(P, M, θ)
model_DDR(θ::Array{Complex{V}, 1}; P::T, M::T) where {T <: Integer, V <: Real} = model_DDR{T, V}(P, M, θ)
model_DDR(P::T, M::T) where T <: Integer = model_DDR{T, Float64}(P, M, zeros(Complex{Float64}, ceil(T, (P - 1) * 0.5) + 1 + (2 * ceil(T, (P - 1) * 0.5) + 1) * (M - 1) + (3 * ceil(T, (P - 1) * 0.5) - 1) * round(T, (M - 1) * M / 2)))


mutable struct model_Wiener_atan{T <: Real} <: Block_model
    h::Array{Complex{T}, 1}       # FIR filter coefficients

    θₐ::Array{Complex{T}, 1}      # Coefficients of atans linear combination
    θᵣ::Array{T, 1}               # Real coefficients for atans

    scale::AbstractFloat          # Input signal normalization parameter

    function model_Wiener_atan{T}(h::Array{Complex{T}, 1}, θₐ::Array{Complex{T}, 1}, θᵣ::Array{T, 1}, scale::AbstractFloat) where T <: Real
        (size(θₐ) != size(θᵣ)) && throw(ArgumentError("Array sizes for atan parameters must be consistent."))
        (0.0 < scale <= 1.0)   || throw(DomainError(scale, "Scale factor must be within the left-open interval (0; 1]."))

        return new{T}(h, θₐ, θᵣ, scale)
    end
end

# Outer constructors
model_Wiener_atan(h::Array{Complex{T}, 1}, θₐ::Array{Complex{T}, 1}, θᵣ::Array{T, 1}, scale::AbstractFloat) where T <: Real = model_Wiener_atan{T}(h, θₐ, θᵣ, scale)
model_Wiener_atan(h::Array{Complex{T}, 1}, θₐ::Array{Complex{T}, 1}, θᵣ::Array{T, 1}) where T <: Real = model_Wiener_atan{T}(h, θₐ, θᵣ, 1.0)


mutable struct model_WH_atan{T <: Real} <: Block_model
    hᵢ::Tuple{Array{T, 1}, Array{T, 1}}          # 1ˢᵗ biquad filter coefficients in (b, a)-notation
    hₒ::Tuple{Array{T, 1}, Array{T, 1}}          # 2ⁿᵈ biquad filter coefficients in (b, a)-notation

    θₐ::Array{Complex{T}, 1}           # Coefficients of atans linear combination
    θᵣ::Array{T, 1}                    # Real coefficients for atans

    scale::AbstractFloat               # Input signal normalization parameter

    function model_WH_atan{T}(hᵢ::Tuple{Array{T, 1}, Array{T, 1}}, hₒ::Tuple{Array{T, 1}, Array{T, 1}}, θₐ::Array{Complex{T}, 1}, θᵣ::Array{T, 1}, scale::AbstractFloat) where T <: Real
        (length(hᵢ[1]) == length(hᵢ[2]) + 1 == length(hₒ[1]) == length(hₒ[2]) + 1 == 3) || throw(ArgumentError("Both IIR filters must be biquadratic."))
        (size(θₐ) != size(θᵣ)) && throw(ArgumentError("Array sizes for atan parameters must be consistent."))
        (0.0 < scale <= 1.0)   || throw(DomainError(scale, "Scale factor must be within the left-open interval (0; 1]."))

        return new{T}(hᵢ, hₒ, θₐ, θᵣ, scale)
    end
end

# Outer constructors
model_WH_atan(hᵢ::Tuple{Array{T, 1}, Array{T, 1}}, hₒ::Tuple{Array{T, 1}, Array{T, 1}}, θₐ::Array{Complex{T}, 1}, θᵣ::Array{T, 1}, scale::AbstractFloat) where T <: Real = model_WH_atan{T}(hᵢ, hₒ, θₐ, θᵣ, scale)
model_WH_atan(hᵢ::Tuple{Array{T, 1}, Array{T, 1}}, hₒ::Tuple{Array{T, 1}, Array{T, 1}}, θₐ::Array{Complex{T}, 1}, θᵣ::Array{T, 1}) where T <: Real = model_WH_atan{T}(hᵢ, hₒ, θₐ, θᵣ, 1.0)


mutable struct model_WH_poly{T <: Real} <: Block_model
    hᵢ::Tuple{Array{T, 1}, Array{T, 1}}          # 1ˢᵗ biquad filter coefficients in (b, a)-notation
    hₒ::Tuple{Array{T, 1}, Array{T, 1}}          # 2ⁿᵈ biquad filter coefficients in (b, a)-notation

    θ ::Array{Complex{T}, 1}                     # Polynomial coefficients

    scale::AbstractFloat                         # Input signal normalization parameter

    function model_WH_poly{T}(hᵢ::Tuple{Array{T, 1}, Array{T, 1}}, hₒ::Tuple{Array{T, 1}, Array{T, 1}}, θ::Array{Complex{T}, 1}, scale::AbstractFloat) where T <: Real
        (length(hᵢ[1]) == length(hᵢ[2]) + 1 == length(hₒ[1]) == length(hₒ[2]) + 1 == 3) || throw(ArgumentError("Both IIR filters must be biquadratic."))
        (0.0 < scale <= 1.0)   || throw(DomainError(scale, "Scale factor must be within the left-open interval (0; 1]."))

        return new{T}(hᵢ, hₒ, θ, scale)
    end
end

# Outer constructors
model_WH_poly(hᵢ::Tuple{Array{T, 1}, Array{T, 1}}, hₒ::Tuple{Array{T, 1}, Array{T, 1}}, θ::Array{Complex{T}, 1}, scale::AbstractFloat) where T <: Real = model_WH_poly{T}(hᵢ, hₒ, θ, scale)
model_WH_poly(hᵢ::Tuple{Array{T, 1}, Array{T, 1}}, hₒ::Tuple{Array{T, 1}, Array{T, 1}}, θ::Array{Complex{T}, 1}) where T <: Real = model_WH_poly{T}(hᵢ, hₒ, θ, 1.0)


struct model_BiLSTM{T <: Chain, V <: Integer} <: NN_model
    chain::T                 # Main model object

    seq_len::V               # Input sequence length
    h_size::V                # Hidden state size

    mlp_layers::Array{V, 1}  # Array of Dense layer sizes
    activation::Function     # Activation function

    config::V                # Model configuration: 0 - deterministic; 1 - VD on each weight; 2 - VD on each weight + neuron + gate sparsity; 3 - L₀ regularization for each weight; 4 - L₀ structured regularization
    is_res::Bool             # Use residual connection
    use_gpu::Bool            # Model generation on GPU device

    function model_BiLSTM{T, V}(chain::T, seq_len::V, h_size::V, mlp_layers::Array{V, 1}, activation::Function, config::V, is_res::Bool, use_gpu::Bool) where {T <: Chain, V <: Integer}
        seq_len <= 0 && throw(DomainError(seq_len, "Sequence length must be a positive number."))
        h_size <= 0 && throw(DomainError(h_size, "Hidden state vector size must be a positive number."))
        any(mlp_layers .<= 0) && throw(DomainError(mlp_layers, "Perceptron layer sizes must be positive numbers."))
        (use_gpu && !CUDA.functional()) && throw(SystemError("GPU device is not available."))
        (config != 0 && is_res == true) && throw(ArgumentError("Variational Dropout for residual networks wasn't implemented."))

        if isempty(chain)
            if config == 0
                lstm  = LSTMCell
                dense = Dense
            elseif config == 1
                lstm  = LSTMCellVD
                dense = DenseVD
            elseif config == 2
                lstm  = LSTMCellVD_gated
                dense = DenseVD
            elseif config == 3
                lstm  = LSTMCell_L₀
                dense = Dense_L₀
            else
                lstm = LSTMCell_L₀_gated
                dense = Dense_L₀_gated
            end

            forward_pass = Recurrence(lstm(2 => h_size, init_kernel = Flux.glorot_uniform, init_recurrent_kernel = Flux.glorot_uniform, bias = true))
            backward_pass = Recurrence(lstm(2 => h_size, init_kernel = Flux.glorot_uniform, init_recurrent_kernel = Flux.glorot_uniform, bias = true))

            BiLSTM(x) = vcat(forward_pass(x), reverse(backward_pass(reverse(x, dims = 2)), dims = 2))[:, round(Int64, seq_len * 0.5) + 1, :]
            #= BiLSTM(x) = vcat(forward_pass(x), reverse(backward_pass(reverse(x, dims = 2)), dims = 2)) =#

            mlp_layers_chain = []
            push!(mlp_layers_chain, dense(h_size * 2 => mlp_layers[1], activation, bias = true, init = Flux.glorot_uniform))
            for i ∈ 1: length(mlp_layers) - 1
                push!(mlp_layers_chain, dense(mlp_layers[i] => mlp_layers[i + 1], activation, bias = true, init = Flux.glorot_uniform))
            end
            push!(mlp_layers_chain, dense(mlp_layers[end] => 2, activation, bias = true, init = Flux.glorot_uniform))

            chain = Chain(BiLSTM, mlp_layers_chain...)

            use_gpu && begin gpu = gpu_device(); chain = chain |> gpu end
        end

        return new{T, V}(chain, seq_len, h_size, mlp_layers, activation, config, is_res, use_gpu)
    end
end

# Outer constructors
model_BiLSTM(chain::T, seq_len::V, h_size::V, mlp_layers::Array{V, 1}, activation::Function, config::V, is_res::Bool, use_gpu::Bool) where {T <: Chain, V <: Integer} = model_BiLSTM{T, V}(chain, seq_len, h_size, mlp_layers, activation, config, is_res, use_gpu)
model_BiLSTM(seq_len::V, h_size::V, mlp_layers::Array{V, 1}, activation::Function, config::V, is_res::Bool, use_gpu::Bool) where V <: Integer = model_BiLSTM{Chain, V}(Chain(), seq_len, h_size, mlp_layers, activation, config, is_res, use_gpu)

(m::model_BiLSTM)(x) = m.is_res ? m.chain(x) + x[:, round(Int64, m.seq_len * 0.5) + 1, :] : m.chain(x)
Flux.@layer :noexpand model_BiLSTM trainable = (chain,)


function save_model(model::model_GMP, filepath::String)
    h5open(filepath * ".hdf5", "w") do file
        g_θ = create_group(file, "model_coefficients")
        g_parameters = create_group(file, "model_parameters")

        dataset_θ = create_dataset(g_θ, "coefficients", eltype(model.θ), (Int(model.N_p),))
        dataset_parameter_names = create_dataset(g_parameters, "parameter_names", UInt8, (24,))
        dataset_parameter_values = create_dataset(g_parameters, "parameter_values", typeof(model.N_p), (8,))

        names = fieldnames(model_GMP)[1: 8]

        write(dataset_θ, model.θ)
        write(dataset_parameter_names, map(c -> UInt8(c), collect(join(String.(names)))))
        write(dataset_parameter_values, collect(map(field -> getfield(model, field), names)))
    end
end


function load_model(model_type::DataType, filepath::String)
    h5open(filepath * ".hdf5", "r") do file
        if model_type <: model_GMP
            # Read parameter names and values
            dataset_parameter_values = file["model_parameters/parameter_values"]
            parameter_values = read(dataset_parameter_values)

            length(parameter_values) == 8 || throw(ArgumentError("File $(filepath * ".hdf5") doesn't contain specified GMP model."))

            dataset_parameter_names = file["model_parameters/parameter_names"]
            parameter_names_int = join(Char.(read(dataset_parameter_names)))
            parameter_names = collect(Symbol(parameter_names_int[i: i + 2]) for i ∈ 1: 3: 24)

            dataset_θ = file["model_coefficients/coefficients"]
            θ = read(dataset_θ)

            return model_GMP(θ; Dict(parameter_names .=> parameter_values)...)
        end
    end
end