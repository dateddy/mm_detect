#!/usr/bin/env python3
"""Independent second labelling of a small sample, to measure agreement.

    python projects/fb_ads_vn/scripts/relabel_v2.py sheets   --out relabel/
    python projects/fb_ads_vn/scripts/relabel_v2.py pictures --out relabel/   # needs prepare_images_v2.py
    python projects/fb_ads_vn/scripts/relabel_v2.py score relabel/gan-nhan-*.xlsx

``sheets`` writes one workbook per annotator with the same ads in a different
order. The current label and the ad id are not in it. ``pictures`` copies the
cropped creatives as M001.jpg and so on. ``score`` prints Krippendorff's alpha
between annotators and how well their majority matches the current label.

The sample follows from data/processed_v2/ads.csv and the seed, so no answer key
is written anywhere: every command draws the same sample again.
"""

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parents[1]))

from projects.fb_ads_vn.adapter.table_v2 import load_v2

YES, NO, UNSURE = "Gây hiểu lầm", "Không gây hiểu lầm", "Không đủ thông tin"
KINDS = ["Thẩm mỹ, làm đẹp", "Thuốc, sức khỏe", "Giảm giá ảo", "Page giả mạo chính chủ", "Dạng khác"]
SURE = ["Chắc chắn", "Phân vân"]
COLUMNS = [("Mã mẫu", 10), ("Tên page", 24), ("Tiêu đề", 28), ("Nội dung quảng cáo", 80),
           ("Nhãn", 20), ("Dạng", 24), ("Mức chắc chắn", 15), ("Ghi chú", 30)]
SHEET = "Gán nhãn"
MAX_CHARS = 3000
GUIDE = [
    ("Cách làm", None),
    ("1.", "Mỗi người gán một file, làm một mình, không trao đổi cho tới khi cả ba người xong."),
    ("2.", "Chỉ điền các cột màu vàng trong sheet “Gán nhãn”. Chọn giá trị trong danh sách thả xuống."),
    ("3.", "Mở ảnh cùng mã trong thư mục “anh” (ví dụ M001.jpg). Không có ảnh thì gán theo phần chữ."),
    ("4.", "Không tra lại quảng cáo trên Meta Ad Library, vì trang đó có thể hiện thông báo xử phạt và làm lộ đáp án."),
    ("5.", "Nội dung quá dài có thể bị che trong ô. Bấm vào ô để đọc đủ ở thanh công thức."),
    ("6.", "Cột “Dạng” chỉ điền khi nhãn là “Gây hiểu lầm”."),
    ("Tiêu chí", None),
    (YES, "Quảng cáo khiến người xem bình thường tin vào điều sai hoặc không có căn cứ, thuộc một trong các dạng dưới đây hoặc tương tự."),
    (KINDS[0], "Phẫu thuật, làm đẹp hứa hẹn quá mức, cam kết kết quả."),
    (KINDS[1], "Thuốc hoặc sản phẩm sức khỏe nói quá công dụng, hứa chữa khỏi."),
    (KINDS[2], "Giá gốc bịa ra, xả kho hoặc khuyến mãi không có thật."),
    (KINDS[3], "Page tự nhận hoặc gây nhầm là trang chính thức của thương hiệu, cơ sở hay cá nhân."),
    (KINDS[4], "Gây hiểu lầm theo cách khác. Ghi rõ ở cột “Ghi chú”."),
    (NO, "Quảng cáo bình thường. Lời lẽ ồn ào, nhiều emoji hay giảm giá thông thường chưa đủ để coi là gây hiểu lầm."),
    (UNSURE, "Chữ và ảnh không đủ để quyết định. Hạn chế dùng."),
    ("Ví dụ cách điền", None),
    ("Nhãn", f"{YES}   |   Dạng: {KINDS[1]}   |   Mức chắc chắn: {SURE[0]}   |   Ghi chú: hứa khỏi hẳn sau 7 ngày"),
]


def draw_sample(df: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """Random distinct texts, one ad each and at most one per page."""
    rng = np.random.default_rng(seed)
    pool = df[df["text_key"] != ""].sort_values("id")
    pool = pool.iloc[rng.permutation(len(pool))].drop_duplicates("text_key")
    pool = pool.iloc[rng.permutation(len(pool))].drop_duplicates("page_id")
    if len(pool) < size:
        raise ValueError(f"only {len(pool)} ads with different texts and pages")
    sample = pool.head(size).reset_index(drop=True)
    sample.insert(0, "code", [f"M{i:03d}" for i in range(1, size + 1)])
    return sample


def _shown(text: str) -> str:
    text = ILLEGAL_CHARACTERS_RE.sub("", text)
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + " […]"


def write_sheet(sample: pd.DataFrame, path: Path) -> None:
    book = Workbook()
    guide = book.active
    guide.title = "Hướng dẫn"
    guide.column_dimensions["A"].width, guide.column_dimensions["B"].width = 26, 110
    font = lambda **k: Font(name="Arial", size=11, **k)
    wrap = Alignment(wrap_text=True, vertical="top")
    for row, (left, right) in enumerate(GUIDE, 1):
        for column, value in ((1, left), (2, right)):
            cell = guide.cell(row, column, value)
            cell.font, cell.alignment = font(bold=column == 1), wrap
        if right is None:
            guide.cell(row, 1).font = font(bold=True, color="1F4E78")

    sheet = book.create_sheet(SHEET)
    line = Side(style="thin", color="D9D9D9")
    box = Border(left=line, right=line, top=line, bottom=line)
    for column, (name, width) in enumerate(COLUMNS, 1):
        cell = sheet.cell(1, column, name)
        cell.font, cell.border = font(bold=True, color="FFFFFF"), box
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        sheet.column_dimensions[cell.column_letter].width = width
    yellow = PatternFill("solid", fgColor="FFF9DB")
    for r, ad in enumerate(sample.itertuples(), 2):
        for column, value in enumerate((ad.code, ad.page_name, ad.title, ad.body), 1):
            cell = sheet.cell(r, column, _shown(value))
            cell.data_type = "s"  # an ad that starts with "=" is text, not a formula
        for column in range(1, len(COLUMNS) + 1):
            cell = sheet.cell(r, column)
            cell.font, cell.alignment, cell.border = font(), wrap, box
            if column > 4:
                cell.fill = yellow
    sheet.freeze_panes = "B2"
    lists = book.create_sheet("Danh sách")
    lists.sheet_state = "hidden"
    for column, (letter, options) in enumerate((("E", [YES, NO, UNSURE]), ("F", KINDS), ("G", SURE)), 1):
        for r, option in enumerate(options, 1):
            lists.cell(r, column, option)
        source = "ABC"[column - 1]
        rule = DataValidation("list", formula1=f"'Danh sách'!${source}$1:${source}${len(options)}", allow_blank=True,
                              showErrorMessage=True, errorTitle="Giá trị không hợp lệ", error="Hãy chọn trong danh sách.")
        sheet.add_data_validation(rule)
        rule.add(f"{letter}2:{letter}{len(sample) + 1}")
    book.active = 0
    book.save(path)


def read_sheet(path: Path, sample: pd.DataFrame) -> pd.Series:
    rows = list(load_workbook(path, read_only=True)[SHEET].iter_rows(min_row=2, max_col=len(COLUMNS), values_only=True))
    answers = {r[0]: r[4] for r in rows if r[0]}
    page_names = {r[0]: r[1] or "" for r in rows if r[0]}
    expected = {c: _shown(p) for c, p in zip(sample["code"], sample["page_name"])}
    if page_names != expected:
        raise ValueError(f"{path}: the ads differ from the sample; use the same ads.csv, --size and --seed")
    bad = {a for a in answers.values() if a not in (YES, NO, UNSURE, None)}
    if bad:
        raise ValueError(f"{path}: unknown labels {bad}")
    return pd.Series(answers).reindex(sample["code"])


def krippendorff_alpha(table) -> float:
    """Nominal alpha. ``table`` has one row per item; None or NaN is a missing answer."""
    pairs, totals = Counter(), Counter()
    for row in table:
        values = [v for v in row if not pd.isna(v)]
        if len(values) < 2:
            continue
        for i, a in enumerate(values):
            totals[a] += 1
            for j, b in enumerate(values):
                if i != j:
                    pairs[a, b] += 1 / (len(values) - 1)
    n = sum(totals.values())
    expected = sum(totals[a] * totals[b] for a in totals for b in totals if a != b) / max(n - 1, 1)
    if expected == 0:
        return float("nan")  # everybody always gave one and the same answer
    return 1 - sum(v for (a, b), v in pairs.items() if a != b) / expected


def score(sample: pd.DataFrame, files: list[Path], seed: int = 0) -> dict:
    answers = pd.concat([read_sheet(f, sample) for f in files], axis=1).to_numpy(dtype=object)
    decided = np.where((answers == YES) | (answers == NO), answers, None)
    rng = np.random.default_rng(seed)
    draws = [krippendorff_alpha(decided[rng.integers(0, len(decided), len(decided))]) for _ in range(500)]
    votes = np.column_stack([(decided == YES).sum(1), (decided == NO).sum(1)])
    settled = votes[:, 0] != votes[:, 1]
    majority, current = votes[settled, 0] > votes[settled, 1], sample["label"].to_numpy()[settled] == 1
    return {
        "ads": len(sample),
        "unanswered": [int(pd.isna(a).sum()) for a in answers.T],
        "not_enough_information": [int((a == UNSURE).sum()) for a in answers.T],
        "alpha": krippendorff_alpha(decided),
        "alpha_95": np.nanpercentile(draws, [2.5, 97.5]).tolist(),
        "with_majority": int(settled.sum()),
        "majority_equals_current_label": float((majority == current).mean()),
        "current_1_majority_no": int((current & ~majority).sum()),
        "current_0_majority_yes": int((~current & majority).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sheets", "pictures", "score"])
    parser.add_argument("files", nargs="*", type=Path, help="Filled workbooks, for score")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/processed_v2")
    parser.add_argument("--out", type=Path, default=Path("relabel"))
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--annotators", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sample = draw_sample(load_v2(args.data), args.size, args.seed)
    if args.command == "sheets":
        args.out.mkdir(parents=True, exist_ok=True)
        for k in range(1, args.annotators + 1):
            path = args.out / f"gan-nhan-nguoi-{k}.xlsx"
            if path.exists():
                parser.error(f"{path} exists and may hold answers; choose another --out")
            write_sheet(sample.sample(frac=1, random_state=args.seed + k), path)
            print(path)
    elif args.command == "pictures":
        target = args.out / "anh"
        target.mkdir(parents=True, exist_ok=True)
        found = 0
        for ad in sample.itertuples():
            source = args.data / "creatives" / f"{ad.id}.jpg"
            if source.exists():
                shutil.copyfile(source, target / f"{ad.code}.jpg")
                found += 1
        print(f"{found} of {len(sample)} pictures copied to {target}")
    else:
        if len(args.files) < 2:
            parser.error("score needs at least two filled workbooks")
        for name, value in score(sample, args.files).items():
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()
