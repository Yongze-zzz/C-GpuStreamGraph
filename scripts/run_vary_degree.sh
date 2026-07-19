python3 scripts/run_split_init_sweep.py \
  --thresholds 32,64,96,120,128,160,256,512 \
  --exe build/hybrid_sssp \
  --update-size /home/hdd/GraphDatasets/uk-2005/10/realistic_update/realistic_shift.update_size \
  --updatefile /home/hdd/GraphDatasets/uk-2005/10/realistic_update/realistic_shift.update \
  --output-dir /home/hdd/yongze/exp/split_init_sweep_uk2005_re \
  --cpu-threads 32