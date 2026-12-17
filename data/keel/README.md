# KEEL data goes here

For each dataset, download the **5-fold cross-validation** partitions from the KEEL
dataset repository (standard classification datasets) and unzip them into a folder
with the dataset's name:

    data/keel/pima/pima-5-1tra.dat
    data/keel/pima/pima-5-1tst.dat
    ...
    data/keel/pima/pima-5-5tst.dat

Datasets used in the plan: iris, wine, pima, wisconsin, heart, bupa, haberman,
newthyroid, glass, ecoli.

Then check everything with:

    python scripts/run_sensef.py --datasets all --dry-run
