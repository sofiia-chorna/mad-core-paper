Extension of MAD-CORE to QCML, the example of the text and the SI. The scripts are as they ran,
with ${QCML_ROOT} for the working folder. QCML itself is not included, its license is CC BY-NC 4.0.

    00_validate.py          our features against the published MAD-CORE features
    02_convert.py           the 33.5 M QCML structures to flat arrays
    03_featurize.py         ecumetric features
    05_nn.py                distance of every structure to MAD-CORE
    06_summary.py           distance statistics, the 74.9 percent within 0.218
    10_fps.py               FPS of the non outliers, with --floor 0.218 for the 114,391 candidates
    11_accrete.py           accretion of the candidates into MAD-CORE, stopped at level 19
    12_accrete_summary.py   composition of each level
    accretion_levels.tsv    its result, the SI table, separation in units of the metric

run.sbatch runs the features and distances, accrete_test.sbatch the FPS and accrete.sbatch the
accretion. run.sbatch also calls 07_select.py and 07_energy.py, which only prepared an
interactive map and are left out.

fps_comparison/ compares the accretion with a fresh FPS of the same 16,891,607 structures, up to
16,384 selections. compare.py and distance.cu run both, fresh.csv and replay.csv list every
selection with its separation and coverage radius, comparison.csv sums them up.
Ids from 16,777,216 on are QCML candidates.
