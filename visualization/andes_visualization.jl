### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ cfda60f3-7624-4908-88d2-e56d3cf5ae67
begin
	import Pkg
	Pkg.build("Conda")
	Pkg.add("Conda")
	Pkg.add("PythonCall")
	Pkg.add("CondaPkg")
	Pkg.add("CSV")
	Pkg.add("DataFrames")
	Pkg.add("PyCall")
	Pkg.add("CairoMakie")
end


# ╔═╡ 3b571378-80b7-47f4-bc98-6262cd6399a8
begin
	using Conda
	Conda.add("andes"; channel="conda-forge")
end

# ╔═╡ ef9ef8ca-011e-11f1-8853-01dee87b1ba1
begin
	using CondaPkg 
	CondaPkg.add("andes")
	
end

# ╔═╡ 444b6222-9083-4007-a225-b628281e0df8
begin
	using PythonCall
	using CSV
	using DataFrames
	using CairoMakie
	using LinearAlgebra, Statistics
	andes = pyimport("andes")
	matplotlib = pyimport("matplotlib")
	np = pyimport("numpy")
	matplotlib.use("inline")
	
	###############INPUT##################
	input_path = "40km_power_200_600.csv"
	######################################
	
	wecc_raw = andes.get_case("wecc/wecc.raw")
	wecc_dyr = andes.get_case("wecc/wecc_full.dyr")
	
	ss_conc = andes.load(wecc_raw, addfile=wecc_dyr, setup=false)

	input = CSV.read(input_path, DataFrame)
	
	bus_conc = pylist([71,76])
end

# ╔═╡ cdd6f155-2f69-4231-88dd-a0dc1fa3c5bc
begin
	####SOUMEN CODE 
	# -----------------------------
	# Helpers
	# -----------------------------
	buscols(prefix, buses) = ["$(prefix) $(i)" for i in buses]

	struct BusRecord
		id::Int
		name::String
		kv::Float64
		bus_type::Int
		area::Int
		vm::Float64
		va::Float64
		lat::Float64
		lon::Float64
	end
	
	"""
	Parse WECC .raw (PSS/E RAW v32 style) and return:
	- bus_ids::Vector{Int}
	- edges::Vector{Tuple{Int,Int}}  (branch connections)
	"""
	function parse_wecc_raw(wecc_raw)
	    lines = readlines(wecc_raw)
	
	    # Find section boundaries (these exist in your file)
	    i_bus_end = findfirst(l -> occursin("End of Bus data", l), lines)
	    i_branch_begin = findfirst(l -> occursin("Begin Branch data", l), lines)
	    i_branch_end = findfirst(l -> occursin("End of Branch data", l), lines)
	
	    @assert i_bus_end !== nothing "Could not find bus section end in RAW."
	    @assert i_branch_begin !== nothing "Could not find branch section begin in RAW."
	    @assert i_branch_end !== nothing "Could not find branch section end in RAW."
	
	    # Bus records start at line 4 in your file:
	    # 1: header, 2: title, 3: comment, then bus lines
	    bus_lines = lines[4:(i_bus_end-1)]
	    buses = BusRecord[]
	    for l in bus_lines
	        s = strip(l)
	        isempty(s) && continue
	        # first field is bus number, like "     1,'CORONADO ...'"
	        parts = split(s, ",")
	        id       = parse(Int,     strip(parts[1]))
			name     = strip(strip(parts[2]), ['\'', ' '])
			kv       = parse(Float64, strip(parts[3]))
			bus_type = parse(Int,     strip(parts[4]))
			area     = parse(Int,     strip(parts[5]))
			vm       = parse(Float64, strip(parts[8]))
			va       = parse(Float64, strip(parts[9]))
			push!(buses, BusRecord(id, name, kv, bus_type, area, vm, va, NaN, NaN))
	    end
	
	    # Branch records between begin+1 and end-1
	    branch_lines = lines[(i_branch_begin+1):(i_branch_end-1)]
	    edges = Tuple{Int,Int}[]
	    for l in branch_lines
	        s = strip(l)
	        isempty(s) && continue
	        parts = split(s, ",")
	        # RAW branch format starts with: I, J, CKT, R, X, B, ...
	        i = parse(Int, strip(parts[1]))
	        j = parse(Int, strip(parts[2]))
	        push!(edges, (i, j))
	    end
	
	    return buses, edges
	end
	
	"""
	Compute 2D coordinates for buses using:
	- shortest-path hop distances on the WECC graph
	- classical MDS (eigendecomposition)
	
	Returns:
	- x::Vector{Float64}, y::Vector{Float64} aligned with bus_ids
	"""
	#= function mds_layout(bus_ids::Vector{Int}, edges::Vector{Tuple{Int,Int}})
	    n = length(bus_ids)
	    idx = Dict(b => k for (k, b) in enumerate(bus_ids))
	
	    # adjacency list
	    nbrs = [Int[] for _ in 1:n]
	    for (a,b) in edges
	        if haskey(idx, a) && haskey(idx, b)
	            ia = idx[a]; ib = idx[b]
	            push!(nbrs[ia], ib)
	            push!(nbrs[ib], ia)
	        end
	    end
	
	    # all-pairs shortest path distances (BFS from each node; hop-count)
	    D = fill(Inf, n, n)
	    for s in 1:n
	        D[s,s] = 0.0
	        q = [s]
	        head = 1
	        while head <= length(q)
	            u = q[head]; head += 1
	            for v in nbrs[u]
	                if D[s,v] == Inf
	                    D[s,v] = D[s,u] + 1.0
	                    push!(q, v)
	                end
	            end
	        end
	    end
	
	    # Replace any disconnected infinities with a large number (WECC should be connected)
	    finite_max = maximum(D[isfinite.(D)])
	    D[.!isfinite.(D)] .= finite_max * 2
	
	    # Classical MDS:
	    # B = -0.5 * J * (D.^2) * J, then take top-2 eigenvectors
	    D2 = D .^ 2
	    J = I - (1/n) * ones(n,n)
	    B = -0.5 * J * D2 * J
	
	    evals, evecs = eigen(Symmetric(B))
	    # eigen returns ascending; take largest two
	    order = sortperm(evals, rev=true)
	    λ1 = max(evals[order[1]], 0.0)
	    λ2 = max(evals[order[2]], 0.0)
	    v1 = evecs[:, order[1]]
	    v2 = evecs[:, order[2]]
	
	    x = sqrt(λ1) .* v1
	    y = sqrt(λ2) .* v2
	    return x, y
	end
	 =#

	"""
	Return x, y plot coordinates directly from geographic coordinates.
	Uses an equirectangular projection scaled to the bounding box of the network.
	Buses with missing coordinates (NaN) are excluded from the output.
	"""
	function geo_layout(buses::Vector{BusRecord})
		valid = filter(b -> !isnan(b.lat) && !isnan(b.lon), buses)

		lat_min, lat_max = extrema(b.lat for b in valid)
		lon_min, lon_max = extrema(b.lon for b in valid)

		# Equirectangular: correct x-scale for latitude distortion
		cos_lat = cosd((lat_min + lat_max) / 2)

		x = [(b.lon - lon_min) * cos_lat for b in buses]
		y = [b.lat - lat_min for b in buses]

		return x, y
	end

	function geo_layout_from_csv(
		buses::Vector{BusRecord},
		edges::Vector{Tuple{Int,Int}},
		csv_path::String
	)
		df = CSV.read(csv_path, DataFrame)

		# Build lookup: id => (lat, lon) — simpler than name matching
		# since the CSV was already matched and has the bus IDs
		id_to_coords = Dict{Int, Tuple{Float64,Float64}}(
			row.id => (row.lat, row.lon)
			for row in eachrow(df)
			if !ismissing(row.lat) && !ismissing(row.lon)
		)

		# Stamp coordinates onto buses by ID
		for (k, bus) in enumerate(buses)
			if haskey(id_to_coords, bus.id)
				lat, lon = id_to_coords[bus.id]
				buses[k] = BusRecord(
					bus.id, bus.name, bus.kv, bus.bus_type,
					bus.area, bus.vm, bus.va, lat, lon
				)
			end
		end

		@info "Coordinates loaded for $(count(b -> !isnan(b.lat), buses)) / $(length(buses)) buses."

		return geo_layout(buses)
	end


	"""
	Load Δf(t,bus) from your CSV.
	Assumes f BusFreq k is already deviation from 60 Hz (Δf in Hz).
	"""
	function load_busfreq_csv(path; buses=1:29)
	    df = CSV.read(path, DataFrame)
	    t = Vector{Float64}(df[!, "Time [s]"])
	    f_cols = ["omega GENROU $(i)" for i in buses]
	    dF_raw = Matrix{Float64}(df[:, f_cols])   # Δf directly
	    dF = dF_raw .- 1.0
		return t, dF
	end
	
	"""
	Precompute RBF weights from grid pixels -> buses
	"""
	function precompute_rbf_weights(x, y; nx=280, ny=180, pad=0.10, gamma=nothing)
	    xmin, xmax = extrema(x)
	    ymin, ymax = extrema(y)
	
	    xpad = pad * (xmax - xmin + eps())
	    ypad = pad * (ymax - ymin + eps())
	
	    xs = range(xmin - xpad, xmax + xpad, length=nx)
	    ys = range(ymin - ypad, ymax + ypad, length=ny)
	
	    nb = length(x)
	    np = nx * ny
	
	    if gamma === nothing
	        # set gamma from typical nearest-neighbor spacing
	        dmin = Float64[]
	        for i in 1:nb
	            di = Inf
	            for j in 1:nb
	                i == j && continue
	                dx = x[i] - x[j]
	                dy = y[i] - y[j]
	                dij = sqrt(dx*dx + dy*dy)
	                di = min(di, dij)
	            end
	            push!(dmin, di)
	        end
	        σ = max(median(dmin), 1e-6)
	        gamma = 1.0 / (2σ^2)
	    end
	
	    W = Matrix{Float64}(undef, np, nb)
	    p = 1
	    for yy in ys
	        for xx in xs
	            @inbounds for i in 1:nb
	                dx = xx - x[i]
	                dy = yy - y[i]
	                W[p, i] = exp(-gamma * (dx*dx + dy*dy))
	            end
	            p += 1
	        end
	    end
	
	    den = vec(sum(W, dims=2))
	    den .= max.(den, eps(Float64))
	    return xs, ys, W, den, gamma
	end
	
	"""
	Animate heatmap (pixel field)
	"""
	function animate_heatmap(t, x, y, dF;
	        outfile="freq_heatmap.mp4", fps=30, nx=280, ny=180, pad=0.10, gamma=nothing)
	
	    nt, nb = size(dF)
	    @assert nb == length(x) == length(y)
	
	    xs, ys, W, den, gamma_used = precompute_rbf_weights(x, y; nx=nx, ny=ny, pad=pad, gamma=gamma)
	
	    maxabs = quantile(vec(abs.(dF)), 0.995)
	    clim = (-maxabs, maxabs)
		#debugging
		#println("maxabs clim: ", maxabs)
	
	    fig = Figure(size=(1200, 650))
	    ax = Axis(fig[1, 1], xlabel="Longitude", ylabel="Latitude",
	              title="WECC frequency deviation heatmap (RBF interpolation on layout)")
	
	    k_obs = Observable(1)
	    Label(fig[2, 1], lift(k_obs) do k
	        "t = $(round(t[k], digits=3)) s   |   γ = $(round(gamma_used, sigdigits=4))"
	    end, tellwidth=false)
	
	    field_obs = lift(k_obs) do k
	        v = dF[k, :]
	        g = (W * v) ./ den
	        reshape(g, (length(xs), length(ys)))'
	    end
	
	    hm = heatmap!(ax, xs, ys, field_obs; colormap=:balance, colorrange=clim)
	    Colorbar(fig[1, 2], hm, label="Δf (Hz)")

		node_obs = lift(k_obs) do k
			dF[k, :]
		end

		scatter!(ax, x, y;
			color = node_obs,
			colormap = :balance,
			colorrange = clim,
			strokecolor = :black,
			strokewidth = 1,
			markersize = 10)
	
	    record(fig, outfile, 1:nt; framerate=fps) do k
	        k_obs[] = k
	    end
	
	    return outfile
	end
end

# ╔═╡ 85b3a44f-040c-44f0-854e-26344493156f
begin
	sim_time = 20                # Total simulation time in seconds
	dt = 0.01                      # Time step in seconds (10 ms)
end

# ╔═╡ 8e7e4fb0-7855-4f35-aed6-e9b450fe4e25
begin
	time = input."Time_s"[1:2000] #20s of data
    time = time .- 200 # This file starts at 200s

	powers = input.Total_Power_kW[1000:3000] #20s of data
	powers = powers .* 0.00001 # Adjusts from kw to ANDES 100 MW p.u.
end

# ╔═╡ 01c09c86-26f9-4ca6-8c61-78eb86fd6002
begin
	for (i, bus_id) in enumerate(bus_conc)
	    ss_conc.add("PQ", Dict(
	        "idx" => "LLM$(i+1)",
	        "bus" => bus_id,
	        "p0" => powers[1],  # Initial power from first time point
	        "q0" => 0,
	        "u" => 1
		))
	end
	
end

# ╔═╡ 430c2ac1-a41f-43ce-b4b3-8364038ff8f4
begin
	ss_conc.PQ.config.p2p = 1.0
	ss_conc.PQ.config.p2i = 0.0
	ss_conc.PQ.config.p2z = 0.0
	ss_conc.PQ.config.q2q = 1.0
	ss_conc.PQ.config.q2i = 0.0
	ss_conc.PQ.config.q2z = 0.0
	ss_conc.PQ.config.pq2z = 0
end

# ╔═╡ 86fad1bf-e7e1-40c8-aefc-1c2256c59284
begin
	for (i,bus_id) in enumerate(bus_conc)
	    for (j, t_event) in enumerate(time)
	        p_val = powers[j]
	        ss_conc.add("Alter", Dict(
	            "model" => "PQ",
	            "dev" => "LLM$(i+1)",
	            "src" => "Ppf",
	            "attr" => "v",
	            "method" => "=",
	            "amount" => np.float64(p_val),
	            "t" => np.float64(t_event)
			))
		end
	end
end


# ╔═╡ 48682de3-00d4-4770-a1b3-25dfaf8de63b
begin
	ss_conc.PQ.Ppf.rec = true
	ss_conc.setup()
	ss_conc.PFlow.run()
	ss_conc.TDS.config.tf = sim_time
	ss_conc.TDS.config.tstep = dt
	ss_conc.TDS.config.criteria = 0
	ss_conc.TDS.config.sparseout = true
	ss_conc.TDS.config.verbose = 0 
	ss_conc.TDS.run(overwrite=true)
	ss_conc.exit_code
	
end

# ╔═╡ cb14de95-f730-40a1-9029-f9249bb0d083
begin
	fig,ax = ss_conc.TDS.plotter.plot(ss_conc.GENROU.omega,savefig="ss_conc_freq.png")

	fig
end

# ╔═╡ a738fa00-9763-4443-b069-1c52b5f0ded0
begin
    ss_conc.TDS.plt.export_csv("conc_results.csv")
end


# ╔═╡ bc0af7eb-c48b-42d3-a6e7-bd19977407bb
begin
	# -----------------------------
	# RUN
	# -----------------------------
	raw_path = pyconvert(String, andes.get_case("wecc/wecc.raw"))
	bus_locations = "bus_locations.csv"
	
	# Choose one scenario
	csv_path = "conc_results.csv"
	# csv_path = "dist_results.csv"
	
	# 1) Get WECC layout from topology
	buses, edges = parse_wecc_raw(raw_path)
	XFull, YFull = geo_layout_from_csv(buses, edges, bus_locations)
	#changed function call

	bus_ids = [b.id for b in buses]
	
	# 2) Load Δf for bus indices 1:29 (ASSUMPTION: these correspond to WECC buses 1..29)
	t, dF = load_busfreq_csv(csv_path; buses=1:29)
	println("dF range: ", extrema(dF))
	
	# 3) Pick layout points for buses 1..29
	# If your BusFreq columns correspond to different bus IDs, we’ll adjust this mapping.
	sel = [findfirst(==(b), bus_ids) for b in 1:29]


	# Debug
	#df_check = CSV.read(csv_path, DataFrame)

	# all_cols = names(df_check)

	# # Print all unique column prefixes to see what signal types exist
	# prefixes = unique([split(c, " ")[1] for c in all_cols if c != "Time [s]"])
	# println("Signal types: ", prefixes)

	# # Then see an example of each type
	# for p in prefixes
	# 	ex = first(filter(c -> startswith(c, p), all_cols))
	# 	println("$p → e.g. '$ex'")
	# end

	# println("Columns (first 10): ", names(df_check)[1:10])
	# println("Size: ", size(df_check))
	# println("Sample values col 2: ", df_check[1:3, 2])

	# println("dF size: ", size(dF))
	# println("dF range: ", extrema(dF))
	# println("Any nonzero? ", any(!=(0.0), dF))



	x = XFull[sel]
	y = YFull[sel]

	println("x values: ", x)
	println("y values: ", y)
	#debugging
	#println("Are any x/y identical? ", length(unique(zip(x,y))) < length(x))

	#= println("x range: ", extrema(x))
	println("y range: ", extrema(y))
	println("dF[:,1] range: ", extrema(dF[:,1])) =#
	
 	coord_keys = collect(zip(x, y))
	unique_coords = unique(coord_keys)

	x_dedup = [c[1] for c in unique_coords]
	y_dedup = [c[2] for c in unique_coords]
	dF_dedup = zeros(size(dF, 1), length(unique_coords))

	for (j, coord) in enumerate(unique_coords)
		idxs = findall(==(coord), coord_keys)
		dF_dedup[:, j] = mean(dF[:, idxs], dims=2)
	end

	println("Reduced from $(length(x)) to $(length(x_dedup)) unique locations")
	println("New gamma will be based on min dist: ", 
		minimum(sqrt((x_dedup[i]-x_dedup[j])^2 + (y_dedup[i]-y_dedup[j])^2) 
			for i in 1:length(x_dedup) for j in 1:length(x_dedup) if i!=j))

 
	# 4) Animate
	animate_heatmap(t, x_dedup, y_dedup, dF_dedup; outfile="freq_heatmap.mp4", fps=30, nx=280, ny=180)
end

# ╔═╡ 5b598d03-43b5-49b9-ba86-26bac40a0589
# ╠═╡ disabled = true
#=╠═╡
begin
	using PythonCall
	andes = pyimport("andes")
	matplotlib = pyimport("matplotlib")
	matplotlib.use("inline")
	andes.config_logger(stream_level=20)
	np = pyimport("numpy")
	
	# setup for WECC
	wecc_raw = andes.get_case("wecc/wecc.raw")
	wecc_dyr = andes.get_case("wecc/wecc_full.dyr")
	ss = andes.load(wecc_raw, addfile=wecc_dyr, setup=false)
	
	# Add a fault instead of tripping generator
	ss.add("Fault", pydict(Dict(
		"bus" => 3,  # Bus where GENROU_1 is connected
		"tf" => 1.0,  # Fault at t=1.0
		"tc" => 1.1,  # Clear at t=1.1 (100ms fault)
		"xf" => 0.0,  # Bolted fault
		"rf" => 0.0
	)))
	
	# Complete system setup
	ss.setup()
	
	# Configure PQ loads for constant power behavior
	ss.PQ.config.p2p = 1
	ss.PQ.config.q2q = 1
	ss.PQ.config.p2z = 0
	ss.PQ.config.q2z = 0
	ss.PQ.pq2z = 0
	
	# Run power flow
	ss.PFlow.run()
	
	# Run simulation through the fault
	ss.TDS.config.tf = 5.0
	ss.TDS.config.criteria = 0
	ss.TDS.run()
	
	# Check system frequency - use Python indexing
	omega_data = ss.GENROU.omega.v
	shape = omega_data.shape
	n_steps = shape[0]
	
	# Get last time step using Python indexing
	final_omega = omega_data[n_steps - 1, :]  # Last row
	final_freq = final_omega * 60  # Convert to Hz
	avg_freq = np.mean(final_freq)
	println("Average system frequency after fault: $(avg_freq) Hz")
	
	# If frequency is too low, apply load shedding
	if avg_freq < 59.8
		println("Applying load shedding...")
		
		# Select buses for load shedding
		n_pq = min(6, pylen(ss.PQ.bus.v))
		shed_buses = [ss.PQ.bus.v[i] for i in 0:(n_pq-1)]
		
		pq_shed_idx = ss.PQ.find_idx(keys="bus", values=pylist(shed_buses))
		println("PQ devices to shed: $pq_shed_idx")
		
		# Get current active power values
		pq_p = ss.PQ.get(src="Ppf", idx=pq_shed_idx, attr="v")
		println("Current load values: $pq_p")
		
		# Shed 10% of load
		pq_p_new = pq_p * 0.9
		println("New load values: $pq_p_new")
		
		# Apply the load shedding
		ss.PQ.set(src="Ppf", idx=pq_shed_idx, attr="v", value=pq_p_new)
		
		# Continue simulation
		ss.TDS.config.tf = 20.0
		ss.TDS.run()
	end
	
	# Plot generator frequencies
	n_gens = pylen(ss.GENROU.idx.v)
	max_plot = min(8, n_gens)
	
	gens_to_plot = collect(0:(max_plot-1))  # Use collect to create proper array
	
	fig, ax = ss.TDS.plt.plot(
	    ss.GENROU.omega,
	    a=pytuple(gens_to_plot),
	    ytimes=60,
	    ylabel="Frequency [Hz]"
	)
	
	fig
end
  ╠═╡ =#

# ╔═╡ Cell order:
# ╠═cfda60f3-7624-4908-88d2-e56d3cf5ae67
# ╠═3b571378-80b7-47f4-bc98-6262cd6399a8
# ╠═ef9ef8ca-011e-11f1-8853-01dee87b1ba1
# ╠═444b6222-9083-4007-a225-b628281e0df8
# ╠═cdd6f155-2f69-4231-88dd-a0dc1fa3c5bc
# ╠═85b3a44f-040c-44f0-854e-26344493156f
# ╠═8e7e4fb0-7855-4f35-aed6-e9b450fe4e25
# ╠═01c09c86-26f9-4ca6-8c61-78eb86fd6002
# ╠═430c2ac1-a41f-43ce-b4b3-8364038ff8f4
# ╠═86fad1bf-e7e1-40c8-aefc-1c2256c59284
# ╠═48682de3-00d4-4770-a1b3-25dfaf8de63b
# ╠═cb14de95-f730-40a1-9029-f9249bb0d083
# ╠═a738fa00-9763-4443-b069-1c52b5f0ded0
# ╠═bc0af7eb-c48b-42d3-a6e7-bd19977407bb
# ╟─5b598d03-43b5-49b9-ba86-26bac40a0589
