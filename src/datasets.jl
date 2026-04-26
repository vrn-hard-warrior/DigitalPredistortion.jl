# Datasets processing.

"""
    Comment
"""
mutable struct dataset_DPD{T <: Real}
    input::Array{Complex{T}, 1}        # Model input
    target::Array{Complex{T}, 1}       # Model output/target/label

    metadata::Dict{String, Any}        # Signal parameters

    gain::Complex{T}                   # Averaged complex gain
    d_size::Int64                      # Dataset size

    function dataset_DPD{T}(input::Array{Complex{T}, 1}, target::Array{Complex{T}, 1}, metadata::Dict{String, Any}) where T <: Real
        gain = maximum(abs.(target)) / maximum(abs.(input))
        d_size = length(input)

        return new{T}(input, target, metadata, gain, d_size)
    end
end

# Outer constructors
dataset_DPD(input::Array{Complex{T}, 1}, target::Array{Complex{T}, 1}, metadata::Dict{String, Any}) where T <: Real = dataset_DPD{T}(input, target, metadata)
dataset_DPD(input::Array{Complex, 1}, target::Array{Complex, 1}, metadata::Dict{String, Any}) = dataset_DPD{Real}(input, target, metadata)
dataset_DPD(input::Array{Complex{T}, 1}) where T <: Real = dataset_DPD{T}(input, zero(input), Dict("" => "", "" => 1))


function split_dataset(dataset::dataset_DPD, ratio::T) where T <: Union{AbstractFloat, Rational}
    0.0 < ratio < 1.0 || throw(DomainError(ratio, "Ratio must be within the range of 0.0 to 1.0."))
    metadata = dataset.metadata

    ratio_idx = floor(Int64, length(dataset.input) * (1.0 - ratio))

    input_data_train, input_data_val = dataset.input[1: ratio_idx], dataset.input[ratio_idx + 1: end]
    target_data_train, target_data_val = dataset.target[1: ratio_idx], dataset.target[ratio_idx + 1: end]

    dataset_train = dataset_DPD(input_data_train, target_data_train, metadata)
    dataset_valid = dataset_DPD(input_data_val, target_data_val, metadata)

    return dataset_train, dataset_valid
end


function loading_dataset(dataset_path::String, dataset_loc::String, N::Integer, datatype::DataType = Float64)
    N < 1 && throw(DomainError(N, "dataset size must be no less than 1."))

    datasets = Dict{String, Array{Complex{datatype}, 1}}()
    metadata = Dict{AbstractString, Any}()
    metadata_description = Base.KeySet{String, Dict{String, Any}}(Dict{String, Any}())

    h5open(dataset_path * ".hdf5", "r") do file
        group = file[dataset_loc]
        group_data_names = keys(group)

        # Open datasets
        for data ∈ group_data_names
            dataset = read(group, data)

            if eltype(dataset) <: Complex
                # Dataset names in group must contain special words
                occursin("input", lowercase(string(data))) && (datasets["input"] = dataset[1: N])

                any(occursin.(["output", "target", "label"], lowercase(string(data)))) && (datasets["target"] = dataset[1: N])
            end
        end

        "metadata" ∈ group_data_names || throw(ErrorException("Group " * dataset_loc * " in " * dataset_path * ".hdf5 must contain 'metadata' dataset."))
        metadata_dataset = group["metadata"]

        lowercase(read(metadata_dataset["Format"])) == "json" ? metadata = JSON.parse(read(metadata_dataset)) : throw(ErrorException("Metadata in group " * dataset_loc * " must be a .json type file."))
        metadata_description = keys(metadata["Description"])
    end

    for k ∈ metadata_description
        lowercase(k) == "sample rate" && begin metadata["Description"]["fs"] = metadata["Description"][k]; delete!(metadata["Description"], k) end
        lowercase(k) == "bandwidth" && begin metadata["Description"]["bw"] = metadata["Description"][k]; delete!(metadata["Description"], k) end
    end

    ("fs" ∈ keys(metadata["Description"]) && "bw" ∈ keys(metadata["Description"])) || throw(ErrorException("Metadata description in group " * dataset_loc * " must contain information about sample rate and signal bandwidth."))

    length(datasets) < 2 ? throw(ErrorException("Group " * dataset_loc * " in " * dataset_path * ".hdf5 doesn't contain any data.")) : dataset = dataset_DPD(datasets["input"], datasets["target"], metadata)

    return dataset
end


function create_flux_dataset(model::model_BiLSTM, dataset::dataset_DPD, batch_size::Integer, use_gpu::Bool)
    (use_gpu && !CUDA.functional()) && throw(SystemError("GPU device is not available."))

    L = model.seq_len
    data_size = dataset.d_size - L

    input  = dataset.input
    target = dataset.target

    data_input  = zeros(Float32, 2, L, data_size)
    #= data_target  = zeros(Float32, 2, L, data_size) =#
    data_target = zeros(Float32, 2, data_size)

    for i ∈ 1: data_size
        data_input_chunk  = transpose(input[i: i + L - 1])
        #= data_target_chunk = transpose(target[i: i + L - 1]) =#
        data_target_chunk = transpose(target[i + round(Int64, model.seq_len * 0.5)])

        data_input[:, :, i]  = vcat(real(data_input_chunk), imag(data_input_chunk))
        #= data_target[:, :, i] = vcat(real(data_target_chunk), imag(data_target_chunk)) =#
        data_target[:, i] = vcat(real(data_target_chunk), imag(data_target_chunk))
    end

    use_gpu && begin gpu = gpu_device(); data_input, data_target = (data_input, data_target) |> gpu end

    return Flux.DataLoader((data_input, data_target), batchsize = batch_size, shuffle = false)
end