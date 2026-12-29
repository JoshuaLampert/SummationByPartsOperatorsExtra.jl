using Documenter
using DocumenterCodeBlocks: CodeBlocks
using DocumenterInterLinks: InterLinks
using SummationByPartsOperatorsExtra
import Changelog

# Provide external links to the SummationByPartsOperators.jl docs (project root and inventory file)
links = InterLinks("SummationByPartsOperators" => ("https://ranocha.github.io/SummationByPartsOperators.jl/stable/",
                                                   "https://ranocha.github.io/SummationByPartsOperators.jl/stable/objects.inv"))

# Define module-wide setups such that the respective modules are available in doctests
DocMeta.setdocmeta!(SummationByPartsOperatorsExtra, :DocTestSetup,
                    :(using SummationByPartsOperatorsExtra);
                    recursive = true)

# Create changelog
Changelog.generate(Changelog.Documenter(),                                   # output type
                   joinpath(@__DIR__, "..", "CHANGELOG.md"),                 # input file
                   joinpath(@__DIR__, "src", "changelog.md");                # output file
                   repo = "JoshuaLampert/SummationByPartsOperatorsExtra.jl", # default repository for links
                   branch = "main",)

makedocs(;
         modules = [SummationByPartsOperatorsExtra],
         authors = "Joshua Lampert <joshua.lampert@uni-hamburg.de>",
         repo = Remotes.GitHub("JoshuaLampert", "SummationByPartsOperatorsExtra.jl"),
         sitename = "SummationByPartsOperatorsExtra.jl",
         format = Documenter.HTML(;
                                  prettyurls = get(ENV, "CI", "false") == "true",
                                  canonical = "https://JoshuaLampert.github.io/SummationByPartsOperatorsExtra.jl/stable",
                                  edit_link = "main"),
         # Improve code blocks in the documentation by using DocumenterCodeBlocks.jl
         plugins = [links, CodeBlocks()],
         # Explicitly specify documentation structure
         pages = ["Home" => "index.md",
             "Upwind operators" => "upwind_operators.md",
             "Development" => "development.md",
             "Reference" => "ref.md",
             "Changelog" => "changelog.md",
             "License" => "license.md"])

deploydocs(;
           repo = "github.com/JoshuaLampert/SummationByPartsOperatorsExtra.jl",
           devbranch = "main",
           push_preview = all(!isempty,
                              (get(ENV, "GITHUB_TOKEN", ""),
                               get(ENV, "DOCUMENTER_KEY", ""))))
