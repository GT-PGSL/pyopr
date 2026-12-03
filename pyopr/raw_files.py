"""Raw-file lists per receiver board for a set of records: OPR's get_raw_files_sub.

Port of (OPR commit cae962a):
- opr/matlab/opr_support/get_raw_files_sub.m, lines 1-82 (file versions other than 414; the 414 renaming branch,
  lines 23-58, raises NotImplementedError)

The board of each wf-adc pair comes from wf_adc_to_board (pyopr.wfs), the file index of each record from
relative_rec_num_to_file_idx_vector and the board folder from get_segment_file_list (both pyopr.data_load), all ported
in stage 01.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import numpy as np

from .data_load import relative_rec_num_to_file_idx_vector, segment_base_dir
from .mfuncs import fullfile
from .wfs import wf_adc_to_board


def _cell(records, name, board_idx):
    """records.<name>{board_idx} (MATLAB 1-based board_idx) from a 1xN cell or a Python list."""
    v = records[name]
    if isinstance(v, np.ndarray) and v.dtype == object:
        return v.ravel(order="F")[board_idx - 1]
    return v[board_idx - 1]


def get_raw_files_sub(param, wf_adc_list, records, recs):
    """Port of get_raw_files_sub.m: for the boards of wf_adc_list (rows [wf adc], MATLAB numbers) and the records
    recs (MATLAB 1-based record numbers, ascending), the raw files each board needs.

    Returns a dict as OPR's load_info: board_idx (list, 1-based), filenames (list per board of full paths, in file
    order), offset (array, one row per board), file_idx (array of 1-based indices into that board's filenames, one
    per record). As in OPR, file_idx is a single field written in every pass of the board loop, so it holds the
    last board's indices (get_raw_files_sub.m lines 10-20)."""
    if int(np.asarray(param["records"]["file"]["version"], dtype=float).ravel()[0]) == 414:
        raise NotImplementedError("file version 414 file names (get_raw_files_sub.m lines 23-58)")
    recs = np.asarray(recs, dtype=np.int64).ravel()
    boards, board_idxs, _ = wf_adc_to_board(param, np.asarray(wf_adc_list, dtype=float).reshape(-1, 2))
    offset_all = np.asarray(records["offset"])
    if offset_all.ndim == 1:
        offset_all = offset_all.reshape(1, -1)
    load_info = {"board_idx": [], "filenames": [], "offset": np.zeros((len(boards), recs.size), dtype=offset_all.dtype),
                 "file_idx": np.zeros(0, dtype=np.int64)}
    for idx, bi in enumerate(board_idxs):
        file_idx = relative_rec_num_to_file_idx_vector(recs, _cell(records, "relative_rec_num", bi))
        # A record that starts in the previous file (negative offset; -2^31 marks a missing record) (lines 12-14)
        first = offset_all[bi - 1, recs[0] - 1]
        if first < 0 and first != -2 ** 31:
            file_idx = np.concatenate([[file_idx[0] - 1], file_idx])
        load_info["offset"][idx, :] = offset_all[bi - 1, recs - 1]
        # [file_idxs,~,load_info.file_idx] = unique(load_info.file_idx) (line 16); 1-based outputs
        file_idxs, inverse = np.unique(file_idx, return_inverse=True)
        load_info["file_idx"] = inverse.astype(np.int64) + 1
        names = _cell(records, "relative_filename", bi)
        names = [str(x) for x in np.asarray(names, dtype=object).ravel(order="F")]
        fn_dir = segment_base_dir(param, bi)                  # get_segment_file_list's first output (line 62)
        load_info["filenames"].append([fullfile(fn_dir, names[int(k) - 1]) for k in file_idxs])
        load_info["board_idx"].append(bi)
    return load_info
