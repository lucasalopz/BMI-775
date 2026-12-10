# BMI-775
This version implements the programs used to generate the data in the powerpoint presentation.

# Random Walk and Moving Average Smoothing, Clustering, and Plotting
```
// build conda environment from sim_20seeds_MW_RW_louv_spec_grinch.yml.
// Run: 
$ python random_experiment.py --N 125 --bin_size 40000 --pi 0.5,0.6 0.8,0.6
$ python plot_ARI.py --N 125
```
# Grinch Smoothing, Clustering, and Plotting
```
// build grinch from cloned grinch github directory as described in https://roy-lab.github.io/grinch/
// replace the grinch.C file with the one in this repository (the only difference is line 161 is uncommented).
// run grinch clustering on a range of neighborhood sizes for each of the 20 seeds.
// estimated run time: 1 hr

$ mkdir -p simulation/N125/output/grinch

$ for file in simulation/N125/data/*.txt; do
    for n in 40000 68399 116960 200000 341998 \
             584804 1000000 1709976 2924018 5000000; do

        ./grinch/grinch -k 10 -n "$n" -l 1 \
        -o "simulation/N125/output/grinch/$(basename "$file" .txt)_n${n}" \
        "$file" "${file%.txt}.bed"

    done
done > /dev/null

$ python random_experiment_GRINCH.py --pi 0.5,0.6 0.8,0.6 --N 125

$ python plot_grinch_ARI.py


```

 
