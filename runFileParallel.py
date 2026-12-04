"""
Parallel version of runFile.ipynb: runs process_unit() on all the good units of an nwb file using several worker processes.

Each unit's result is saved to its own pickle file in unit_dir as soon as it is done, so if the run is interrupted
(crash, Ctrl-C) running the same command again only fits the units that are missing.  When all units are done the results
are gathered in a single DataFrame and saved to out_pkl (same format as resultsDF in runFile.ipynb).

The fitted models (STRF, seg, seg+ID LG/DG for spectrogram and MPS, and the PCAs) of each unit are saved in
model_dir/<nwb name>_<unit>/<unit>_<model>.pkl (model_dir defaults to unit_dir).  By default they are "slim": without the
covariance matrices (see strfpy.calcSegmentedModel.slim_unit_models), ~ a few MB per unit.  --full_models saves everything
(~1 GB per unit with nPCs = 100).  --no_models saves no models.

Adding pSNR to old results: unit files written before the permutation test of the SNR was added (no 'pSNR' key) are
updated in place: process_unit_snr() (~30-60 s per unit with nPerm=10000, no model fits) calculates pSNR and the unit file is rewritten with
the pSNR added.  These quick updates run first, with --nWorkersSNR workers, then the missing units are fitted.
--snr_only only does the updates (no model fits).  The snr recalculated by process_unit_snr() is checked against the
saved one: if they differ (data or code changed) the unit is not updated and is listed at the end.

Memory: the seg+ID fits store one (nb x nb) auto-covariance matrix per stimulus, where nb = 25 Laguerre x 2 events x nPCs.
With nPCs = 100 a unit peaks at ~17 GB, so 6 workers use ~100 GB.  The memory grows as nPCs^2: reduce the number of workers
for larger nPCs (e.g. nPCs = 200 needs ~4x more memory per unit).

Usage (in the strf environment), e.g. the 100 PC run:
    ~/opt/anaconda3/envs/strf/bin/python runFileParallel.py --nPCs 100 --segmentBuffer 30 --nWorkers 6 \
        --out "/Users/frederictheunissen/Work Data/OperantEphys/NWB_Files/HpiPur2667F_site02_240905_072851_pb_op_ks4_lat_250215_100PCs.pkl"
Only adding pSNR to the results of a site (no fits):
    ~/opt/anaconda3/envs/strf/bin/python runFileParallel.py --snr_only --nwb_file <site>.nwb --out <strf_output>/<site>.pkl
To keep it running after closing the terminal, start it with nohup ... > run.log 2>&1 &
"""
import os

# Number of BLAS/LAPACK threads per worker.  This must be set before numpy is imported.  With spawn (the macOS default)
# each worker re-imports this file, so the setting also applies to the workers.
THREADS_PER_WORKER = os.environ.get('THREADS_PER_WORKER', '5')
for var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(var, THREADS_PER_WORKER)

import argparse
import contextlib
import io
import pickle
import tempfile
import time
import warnings

import matplotlib
matplotlib.use('Agg')   # process_unit makes figures - no display in the workers
import pandas as pd


def write_unit_file(unit_dir, unit, result):
    """Writes unit_dir/unit_<unit>.pkl through a temporary file so that an interrupted write never leaves a corrupt file"""
    path = os.path.join(unit_dir, 'unit_%d.pkl' % unit)
    tmp = path + '.tmp%d' % os.getpid()
    with open(tmp, 'wb') as f:
        pickle.dump(result, f)
    os.replace(tmp, path)


def read_unit_file(unit_dir, unit):
    with open(os.path.join(unit_dir, 'unit_%d.pkl' % unit), 'rb') as f:
        return pickle.load(f)


def run_one_unit(args):
    """Fits all the models for one unit and saves the result in unit_dir/unit_<unit>.pkl"""
    nwb_file, unit, segmentBuffer, nPCs, unit_dir, model_dir, slim_models, verbose = args
    warnings.filterwarnings('ignore')

    # trnDirectFit writes temporary files in tempdir/<nwb identifier>, which is shared by all the units of a file:
    # give each unit its own tempdir so that workers do not overwrite each other's files.
    tempfile.tempdir = tempfile.mkdtemp(prefix='strfpy_u%d_' % unit)

    from strfpy.calcSegmentedModel import process_unit

    t0 = time.time()
    with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO()):
        result = process_unit(nwb_file, unit, model_dir=model_dir, segmentBuffer=segmentBuffer, nPCs=nPCs, slim_models=slim_models)

    # result is None when the unit has no valid trials: the None is saved anyway so that a resumed run does not try this unit again
    write_unit_file(unit_dir, unit, result)
    if result is None:
        print('unit %d skipped: no valid trials' % unit, flush=True)
    else:
        print('unit %d done in %.0f min: pSNR %.3f r2segIDModelLG %.3f r2STRF %.3f'
              % (unit, (time.time() - t0)/60, result['pSNR'], result['r2segIDModelLG'], result['r2STRF']), flush=True)


def add_pSNR_one_unit(args):
    """Adds pSNR (process_unit_snr) to an existing unit result file.  Returns (unit, status)."""
    nwb_file, unit, unit_dir, verbose = args
    warnings.filterwarnings('ignore')
    from strfpy.calcSegmentedModel import process_unit_snr

    result = read_unit_file(unit_dir, unit)
    with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO()):
        snrResult = process_unit_snr(nwb_file, unit)
    if snrResult is None:
        print('unit %d: no valid trials now - not updated' % unit, flush=True)
        return unit, 'no valid trials'
    # Same data and code: the snr must be the same as the saved one
    if abs(snrResult['snr'] - result['snr']) > 1e-9*max(1.0, abs(result['snr'])):
        print('unit %d: snr changed (saved %g, now %g) - not updated' % (unit, result['snr'], snrResult['snr']), flush=True)
        return unit, 'snr mismatch'
    result['pSNR'] = snrResult['pSNR']
    write_unit_file(unit_dir, unit, result)
    print('unit %d: added pSNR %.4f (snr %.4f)' % (unit, result['pSNR'], result['snr']), flush=True)
    return unit, 'updated'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nwb_file', default='/Users/frederictheunissen/Work Data/OperantEphys/NWB_Files/HpiPur2667F_site02_240905_072851_pb_op_ks4_lat_250215.nwb')
    parser.add_argument('--out', required=True, help='pickle file for the results DataFrame')
    parser.add_argument('--unit_dir', default=None, help='folder for the per-unit results (default: <out without .pkl>_units)')
    parser.add_argument('--nPCs', type=int, default=50, help='number of PCs of the seg+ID features')
    parser.add_argument('--segmentBuffer', type=int, default=30, help='ms of stimulus before each event in the seg+ID windows')
    parser.add_argument('--nWorkers', type=int, default=6, help='number of units fitted in parallel')
    parser.add_argument('--nWorkersSNR', type=int, default=8, help='number of units in parallel when only adding pSNR (up to ~8 GB each with nPerm=10000)')
    parser.add_argument('--snr_only', action='store_true', help='only add pSNR to existing unit files - do not fit missing units')
    parser.add_argument('--model_dir', default=None, help='folder for the fitted models (default: unit_dir)')
    parser.add_argument('--full_models', action='store_true', help='save the full models, including the covariance matrices')
    parser.add_argument('--no_models', action='store_true', help='do not save the models')
    parser.add_argument('--verbose', action='store_true', help='show the output of process_unit')
    args = parser.parse_args()

    unit_dir = args.unit_dir if args.unit_dir is not None else os.path.splitext(args.out)[0] + '_units'
    os.makedirs(unit_dir, exist_ok=True)
    model_dir = None if args.no_models else (args.model_dir if args.model_dir is not None else unit_dir)

    # The good units, as in runFile.ipynb
    import pynwb
    with pynwb.NWBHDF5IO(args.nwb_file, mode='r') as nwb_io:
        units = nwb_io.read().units.to_dataframe()
    good_units = list(units[units.group == 'good'].index)

    # Sort the units: missing (full fit), done but without pSNR (quick update), done
    todo, todoSNR = [], []
    for u in good_units:
        if not os.path.exists(os.path.join(unit_dir, 'unit_%d.pkl' % u)):
            todo.append(u)
        else:
            result = read_unit_file(unit_dir, u)
            if result is not None and 'pSNR' not in result:
                todoSNR.append(u)
    print('%d good units: %d to fit, %d to add pSNR' % (len(good_units), 0 if args.snr_only else len(todo), len(todoSNR)), flush=True)

    from multiprocessing import Pool
    notUpdated = []
    if len(todoSNR) > 0:
        print('Adding pSNR with %d workers' % args.nWorkersSNR, flush=True)
        with Pool(args.nWorkersSNR) as pool:
            status = pool.map(add_pSNR_one_unit, [(args.nwb_file, u, unit_dir, args.verbose) for u in todoSNR], chunksize=1)
        notUpdated = [(u, s) for u, s in status if s != 'updated']

    if len(todo) > 0 and not args.snr_only:
        print('Fitting with %d workers x %s threads (nPCs = %d, segmentBuffer = %d)'
              % (args.nWorkers, THREADS_PER_WORKER, args.nPCs, args.segmentBuffer), flush=True)
        with Pool(args.nWorkers) as pool:
            pool.map(run_one_unit, [(args.nwb_file, u, args.segmentBuffer, args.nPCs, unit_dir, model_dir, not args.full_models, args.verbose)
                                    for u in todo], chunksize=1)

    # Gather the results of all the units that are done in the summary DataFrame
    results = []
    skipped = []
    missing = []
    for u in good_units:
        if not os.path.exists(os.path.join(unit_dir, 'unit_%d.pkl' % u)):
            missing.append(u)
            continue
        result = read_unit_file(unit_dir, u)
        if result is None:
            skipped.append(u)
        else:
            results.append(result)
    pd.DataFrame(results).to_pickle(args.out)
    print('Saved %d units to %s' % (len(results), args.out), flush=True)
    if len(skipped) > 0:
        print('Skipped %d units with no valid trials: %s' % (len(skipped), skipped), flush=True)
    if len(missing) > 0:
        print('%d units not fitted yet: %s' % (len(missing), missing), flush=True)
    if len(notUpdated) > 0:
        print('pSNR not added for %d units: %s' % (len(notUpdated), notUpdated), flush=True)


if __name__ == '__main__':
    main()
