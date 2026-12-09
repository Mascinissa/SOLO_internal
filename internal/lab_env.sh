# Lab cluster settings for solo.measure (source before launching evaluations on the lab cluster)
export SOLO_SLURM_CONSTRAINT="dalma&avx2&compute&dalmac"   # paper machine: dual Xeon E5-2680 v4 nodes
export SOLO_SLURM_EXCLUDE="dn105"
export SOLO_SLURM_RESERVATION="c2"
