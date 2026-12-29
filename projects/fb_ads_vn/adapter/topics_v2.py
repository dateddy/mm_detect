"""Coarse topic of an ad, by keywords, for reporting scores within a topic.

Labels follow topics closely in this data, so a model can score well by telling
topics apart. The topic is only used to slice results. It is never a model input,
which is why the rules may look at the page name.

The first group that matches wins, in the order of ``RULES``. The rules were
written while reading development samples of 230 texts, without looking at labels
or model scores, and then checked on other texts (BRAIN/10_FB_ADS_V2.md).
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

OTHER = "other"

# (topic, words in the page name, words in the page name or the text)
RULES = [
    ("film_novel",
     r"^ns[\s_-]|drama|short ?(?:s|max|tv|film|movie|video)|\bshort\b|novel|fiction|netshort|njgx|\breading\b|\biread|^book-?\d|"
     r"\bstor(?:y|ies)\b|bookyard|phim|truyện|\breels?\b",
     r"phim|truyện|tập tiếp theo|chương tiếp|toàn tập|trọn bộ|next chapters?|all chapters|more chapters|full (?:series|episodes?|movie)|"
     r"watch more videos|xem tiếp|seguir mirando|\(dubbed\)|\bepisodes?\b|\bchapters?\b|\bdrama\b|tổng tài|tỷ phú|billionaire|"
     r"\bmy (?:husband|fiancé|ex)\b|\bceo\b.*\b(?:love|marr|wife)|xem ngay! còn \d+ tập"),
    ("gambling",
     r"\b(?:qq|mb|sc|jun|bet|win|ok|hi|new|shbet|f|kubet|vn|uu|rr|xx|gk)\s?(?:8|9|6)\d\b|casino|\bbet\b",
     r"casino|nạp đầu|cá cược|nổ hũ|\bb[\s.\-]?c[\s.\-]?r\b|baccarat|t[à.]*i x[ỉi]u|soi cầu|nhà cái|\bslots?\b.*\bjackpot|jackpot|"
     r"t\.?0\.?0\.?[lⅼ]"),
    ("news_property",
     r"kinh tế|tài chính|bất động sản|địa ốc|\bmoney\b|tiền đẻ|\bindex\b|economics|báo chí|tin tức|\bnews\b|căn hộ|vinhomes|chung cư|"
     r"\b(?:sun|vin)\s?(?:urban|group|city)|realty|real estate|chứng khoán|đầu tư",
     r"căn hộ|chung cư|đất nền|bất động sản|địa ốc|biệt thự|liền kề|shophouse|cổ phiếu|chứng khoán|giá vàng|lãi suất"),
    ("beauty_health",
     r"thẩm mỹ|phòng khám|da liễu|nha khoa|dental|\bbs\.?\b|bác sĩ|doctor|dược|đông y|spa\b|mỹ phẩm|cosmetic|skincare|beaut[eéy]|"
     r"phun xăm|trị (?:nám|sẹo|mụn)|weight loss|your body|new you|day challenge|gluta|cetaphil|watsons|guardian|nutrition|clinic|chăm da|pharma|bệnh viện",
     r"thẩm mỹ|phẫu thuật|trị (?:nám|sẹo|mụn)|\bnám\b|tàn nhang|mụn|sẹo|căng da|nâng (?:cơ|mũi|ngực)|hút mỡ|hủy mỡ|giảm (?:cân|mỡ|béo)|"
     r"siết eo|răng sứ|niềng răng|cắt mí|nhấn mí|phun (?:môi|mày|xăm)|collagen|mỹ phẩm|mĩ phẩm|kem dưỡng|dưỡng (?:da|ẩm|trắng)|serum|"
     r"skincare|\bskin\b|wrinkle|anti-?aging|whitening|chân mày|xương khớp|đau (?:lưng|khớp|đầu|nhức)|tiểu đường|huyết áp|dạ dày|"
     r"mất ngủ|thải độc|viên uống|thảo (?:dược|mộc)|đông y|bác sĩ|\bthuốc\b(?! lá)|bệnh nhân|điều trị|liệu trình|menopause|weight loss|"
     r"lose weight|\bfasting\b|pain relief|joint pain|supplement|son môi|kem chống nắng|tan mỡ|gluta|teeth|mỡ bụng|trẻ hóa"),
    ("app_game",
     r"\bai\b|\bapp\b|\bgames?\b|puzzle|vpn|language|learn",
     r"\bapp\b|ứng dụng|\bgames?\b(?![\s-]chang)|tải (?:ngay|về|app|game)|download|install (?:now|the|for)|\bsummons?\b|gift ?code|giftcode|tân thủ|"
     r"tam quốc|vpn|chatbot|\bai\b (?:tool|video|photo|generator|assistant)|video ai|télécharge|descarg|puzzle|小游戏"),
    ("shopping",
     r"\bshop|store|tổng kho|gia dụng|\bkho\b|fashion|thời trang|boutique|luxury|zealangel|brightmeteors|couture|jewel|outlet|deals?\b|"
     r"hàng hiệu|bách hóa|leather|apparel|sports?\b|\bnails?\b",
     r"\d+\s?k\b|\d{2,3}\.000\s?(?:đ|₫|vnd)|xả kho|xả hàng|free ?ship|miễn (?:phí )?(?:ship|vận chuyển)|phí ship|\bship\b|shipping|"
     r"\bsale\b|% ?off\b|giảm giá|giảm \d+%|đặt hàng|mua \d+ tặng|buy \d+|\bcombo\b|người (?:đã )?mua|đã mua|"
     r"size [smlx\d]|full size|chất liệu|chất vải|\báo\b|\bquần\b|\bváy\b|\bđầm\b|\bgiày\b|\bdép\b|\btúi\b|shop now|"
     r"\bcordless\b|\bwaterproof\b|\bgift\b|limited (?:time|stock|sizes)|\$\d+"),
]
_COMPILED = [(topic, re.compile(page), re.compile(text, re.DOTALL)) for topic, page, text in RULES]
TOPICS = [topic for topic, _, _ in RULES] + [OTHER]


def _plain(text: str) -> str:
    """Lower case, styled letters made plain, "m_ỡ" and "M,ỡ" joined."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"(?<=[^\W\d_])[_,](?=[^\W\d_])", "", text)


def topic_of(text: str, page_name: str = "") -> str:
    text, page = _plain(text), _plain(page_name).strip()
    for topic, in_page, in_text in _COMPILED:
        if in_page.search(page) or in_text.search(text) or in_text.search(page):
            return topic
    return OTHER


def assign_topics(df: pd.DataFrame) -> pd.Series:
    """Topic per ad. Needs ``text`` and ``page_name``."""
    pairs = df[["text", "page_name"]].drop_duplicates()
    known = {(t, p): topic_of(t, p) for t, p in pairs.itertuples(index=False)}
    return pd.Series([known[t, p] for t, p in zip(df["text"], df["page_name"])], index=df.index, name="topic")
