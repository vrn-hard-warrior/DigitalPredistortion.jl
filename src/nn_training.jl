# PA and DPD model training for NN Models.

"""
    Comment
"""
function estimate_PA!(model::NN_model, algorithm::NN_algorithm, dataset::dataset_DPD, verbose::Bool = false, filepath::String = "")
    algorithm.batch_size > dataset.d_size && throw(DomainError(algorithm.batch_size, "Batch size must not exceed dataset size."))
    use_gpu = model.use_gpu

    # Parameters initialization
    N_epochs   = algorithm.N_epochs
    batch_size = algorithm.batch_size

    # Adam hyperparameters
    η = algorithm.η
    β = (algorithm.β₀, algorithm.β₁)
    ϵ = algorithm.ϵ

    is_prune = algorithm.is_prune
    (is_prune && model.config != 0) && throw(ArgumentError("Either regularization or pruning must be selected."))

    # Flux DataLoader generation
    TrainLoader = create_flux_dataset(model, dataset, batch_size, use_gpu)

    # Initialise optimiser
    opt_state = Flux.setup(Adam(η[1][1], β, ϵ), model)
    schedule_idx = 1

    function Loss(ŷ, y, m, train_size, config)
        #= loss = Flux.Losses.mse(ŷ, y; agg = Flux.mean) =#
        loss = Flux.mean(log.(1 .+ abs.(ŷ - y)))

        if config == 1 || config == 2
            loss_KL = []
            fmapstructure(x -> push!(loss_KL, compute_KL(x, train_size)), m; exclude = x -> x isa Union{LSTMCellVD, LSTMCellVD_gated, DenseVD})
            return loss + sum(loss_KL)
        elseif config == 3
            loss_L₀ = []
            fmapstructure(x -> push!(loss_L₀, compute_reg(x)), m; exclude = x -> x isa Union{LSTMCell_L₀, Dense_L₀})
            return loss + sum(loss_L₀)
        else
            return loss
        end
    end

    config = model.config
    train_size = dataset.d_size

    # Pruning scenario
    pruning_mask = is_prune ? prune_idx(model) : nothing

    for epoch ∈ 1: N_epochs
        verbose && begin print("Loss on $(epoch) epoch: "); loss_log = Float32[] end
        for (input, label) ∈ TrainLoader
            Flux.reset!(model)
            val, grads = Flux.withgradient(model) do m
                output = m(input)
                Loss(output, label, m, train_size, config)
            end

            verbose && push!(loss_log, val)

            grads = is_prune ? fmap((x, y) -> x .* y, grads[1], pruning_mask, exclude = v -> (v isa AbstractArray) && (ndims(v) == 2)) : grads[1]

            Flux.update!(opt_state, model, grads)
        end

        if epoch == η[schedule_idx][2] && epoch != N_epochs
            schedule_idx += 1
            Flux.adjust!(opt_state, η[schedule_idx][1])
        end

        if verbose
            if config != 0
                print("$(@sprintf("%.10f", Flux.mean(loss_log))), ")

                _, pruned_num = compute_model_complexity(model)
                println("$(pruned_num) parameters")
            else
                println("$(@sprintf("%.10f", Flux.mean(loss_log)))")
            end
        end
    end

    model.use_gpu && (model |> cpu)

    isempty(filepath) || jldsave(filepath; model_state = Flux.state(model))

    return nothing
end


function compute_model_output(model::model_BiLSTM, dataset::dataset_DPD)
    data_size  = dataset.d_size - model.seq_len
    dataloader = create_flux_dataset(model, dataset, data_size, model.use_gpu)

    input = first(dataloader)[1]

    output = model(input) |> cpu

    #= output_symbol = output[:, round(Int64, model.seq_len * 0.5) + 1, :] =#
    output_symbol = output[:, :]
    output_symbol = output_symbol[1, :] + im * output_symbol[2, :]

    return output_symbol
end