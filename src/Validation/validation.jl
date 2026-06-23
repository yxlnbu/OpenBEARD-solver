module Validation

export calc_p2p, calc_rms, calc_kurtosis, calc_skewness
export dtw_distance, frechet_distance, envelope_spectrum
export load_dirg_dataset, load_hit_twins_dataset, load_uored_dataset

include("metrics.jl")
include("dataset_loaders.jl")

end # module Validation
