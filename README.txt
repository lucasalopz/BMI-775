

// build conda environment from sim_20seeds_MW_RW_louv_spec_grinch.yml.
// Run: 
$ python random_experiment.py --N 1000 --pi 0.5,0.6 0.8,0.6
$ python plot_clustering.py




// build grinch from cloned grinch github directory as described in https://roy-lab.github.io/grinch/
// run grinch clustering on a range of neighborhood sizes for each of the 20 seeds.
// estimated run time: 1 hr
$ for file in simulation/data/*.txt; do
    for n in 500 1000 2000 4000 8000 12500 20000 30000 50000 75000 100000 125000 150000 200000 250000 350000 499500; do
        ./grinch/grinch -k 10 -n "$n" -l 1 \
        -o "simulation/output/grinch/$(basename "$file" .txt)_n${n}" \
        "$file" "${file%.txt}.bed"
    done
done > /dev/null

$ python random_experiment_GRINCH.py --pi 0.5,0.6 0.8,0.6 --N 1000

$ python plot_grinch_ARI.py


///////////////////////////////////////////////////////////////////////

// new simulations
python random_experiment.py --N 125 --bin_size 40000 --pi 0.5,0.6 0.8,0.6

python plot_ARI.py --N 125


mkdir -p simulation/N125/output/grinch

for file in simulation/N125/data/*.txt; do
    for n in 40000 68399 116960 200000 341998 \
             584804 1000000 1709976 2924018 5000000; do

        ./grinch/grinch -k 10 -n "$n" -l 1 \
        -o "simulation/N125/output/grinch/$(basename "$file" .txt)_n${n}" \
        "$file" "${file%.txt}.bed"

    done
done > /dev/null

python random_experiment_GRINCH.py --pi 0.5,0.6 0.8,0.6 --N 125

python plot_grinch_ARI.py
 

