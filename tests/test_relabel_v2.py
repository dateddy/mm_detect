"""Tests of the relabelling sheets and the agreement score."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

openpyxl = pytest.importorskip("openpyxl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from projects.fb_ads_vn.scripts import relabel_v2 as R


@pytest.fixture
def ads():
    n = 60
    return pd.DataFrame({
        "id": [str(1000 + i) for i in range(n)], "page_id": [str(i // 2) for i in range(n)],
        "page_name": [f"Trang {i // 2}" for i in range(n)], "label": [i % 2 for i in range(n)],
        "title": "Mua", "body": ["=1+1" if i % 5 == 0 else f"nội dung {i}" for i in range(n)],
        "text_key": ["" if i == 3 else f"k{i // 3}" for i in range(n)]})


def test_alpha_matches_krippendorffs_worked_example():
    # Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", nominal data: 0.743
    nan = np.nan
    observers = [[1, 2, 3, 3, 2, 1, 4, 1, 2, nan, nan, nan], [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, nan, 3],
                 [nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, nan], [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, nan]]
    assert R.krippendorff_alpha(np.array(observers).T) == pytest.approx(0.743, abs=5e-4)


def test_sample_repeats_no_text_or_page_and_is_reproducible(ads):
    sample = R.draw_sample(ads, 12, 0)
    assert sample["text_key"].is_unique and sample["page_id"].is_unique and "" not in set(sample["text_key"])
    assert sample.equals(R.draw_sample(ads.sample(frac=1, random_state=1), 12, 0))


def test_sheets_hide_the_label_and_score_reads_them_back(ads, tmp_path):
    sample = R.draw_sample(ads, 12, 0)
    files = []
    for k in range(3):
        path = tmp_path / f"{k}.xlsx"
        R.write_sheet(sample.sample(frac=1, random_state=k), path)
        book = openpyxl.load_workbook(path)
        cells = [c for sheet in book for row in sheet.iter_rows() for c in row]
        values = {str(c.value) for c in cells}
        assert not values & set(sample["id"]) and all(c.data_type != "f" for c in cells)
        sheet = book[R.SHEET]
        label = dict(zip(sample["code"], sample["label"]))
        for row in range(2, 14):
            code = sheet.cell(row, 1).value
            answer = R.YES if label[code] else R.NO
            if k == 2 and code == "M001":
                answer = R.UNSURE
            sheet.cell(row, 5).value = answer
        book.save(path)
        files.append(path)
    result = R.score(sample, files)
    assert result["alpha"] == 1 and result["majority_equals_current_label"] == 1
    assert result["not_enough_information"] == [0, 0, 1] and result["with_majority"] == 12
    with pytest.raises(ValueError):
        R.score(R.draw_sample(ads, 12, 5), files)
