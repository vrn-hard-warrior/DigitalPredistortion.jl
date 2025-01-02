using DigitalPredistortion
using Documenter

DocMeta.setdocmeta!(DigitalPredistortion, :DocTestSetup, :(using DigitalPredistortion); recursive=true)

makedocs(;
    modules=[DigitalPredistortion],
    authors="Nick Guterman",
    sitename="DigitalPredistortion.jl",
    format=Documenter.HTML(;
        canonical="https://vrn_hard_warrior.github.io/DigitalPredistortion.jl",
        edit_link="master",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo="github.com/vrn_hard_warrior/DigitalPredistortion.jl",
    devbranch="master",
)
