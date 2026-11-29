# ruff: noqa: E501  (verbatim ncu CSV lines)
"""Spec P2.2 part A, gate point 3: the Nsight Compute CSV reader (no GPU counters needed)."""

from __future__ import annotations

import pytest

from drawing_extraction.engine import ncu_report

CSV = """==PROF== Connected to process 1234
==PROF== Disconnected from process 1234
"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"
"0","1234","python","host","_prep_kernel","1","7","(128, 1, 1)","(18240, 1, 1)","0","8.6","Command line profiler metrics","dram__bytes_read.sum","Mbyte","4.70"
"0","1234","python","host","_prep_kernel","1","7","(128, 1, 1)","(18240, 1, 1)","0","8.6","Command line profiler metrics","dram__bytes_write.sum","Mbyte","56.03"
"1","1234","python","host","_prep_kernel","1","7","(128, 1, 1)","(18240, 1, 1)","0","8.6","Command line profiler metrics","dram__bytes_read.sum","Kbyte","4,700.5"
"1","1234","python","host","_prep_kernel","1","7","(128, 1, 1)","(18240, 1, 1)","0","8.6","Command line profiler metrics","dram__bytes_write.sum","Gbyte","0.056"
"1","1234","python","host","_prep_kernel","1","7","(128, 1, 1)","(18240, 1, 1)","0","8.6","Command line profiler metrics","gpu__time_duration.sum","usecond","120"
"""


def test_parse_scales_units_and_keeps_only_dram_metrics() -> None:
    rows = ncu_report.parse(CSV)
    assert len(rows) == 4
    assert rows[0]["bytes"] == pytest.approx(4.70e6)
    assert rows[2]["bytes"] == pytest.approx(4_700.5e3)
    t = ncu_report.totals(rows)
    assert t["read_bytes"] == pytest.approx(4.70e6 + 4.7005e6)
    assert t["write_bytes"] == pytest.approx(56.03e6 + 56e6)
    assert t["kernels"]["_prep_kernel"]["launches"] == 2


def test_parse_refuses_a_run_without_counters() -> None:
    text = "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters"
    with pytest.raises(ncu_report.NcuReportError):
        ncu_report.parse(text)


def test_unknown_unit_is_an_error() -> None:
    bad = CSV.replace('"Mbyte","4.70"', '"furlong","4.70"')
    with pytest.raises(ncu_report.NcuReportError):
        ncu_report.parse(bad)
