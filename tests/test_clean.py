import pytest

from src.preprocessing import clean_text, dup_key


@pytest.mark.parametrize("raw, expected", [
    ("Thầy dạy rất nhiệt tình , hoà đồng   !!!", "thầy dạy rất nhiệt tình , hòa đồng !"),
    ("khoẻ không , quý thầy ?", "khỏe không , quý thầy ?"),        # "quý" phải giữ nguyên
    ("giảng viên wzjwz123 dạy hay", "giảng viên wzjwz dạy hay"),
    ("xem slide tại https://example.com nhé", "xem slide tại nhé"),
    ("<b>hay</b> quá", "hay quá"),
    ("thuỷ lợi", "thủy lợi"),
    ("hoàng", "hoàng"),                                              # "oà" không ở cuối âm tiết
    ("", ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_normalizes_unicode_nfc():
    decomposed = "ệ"  # "ệ" viết dạng tổ hợp
    assert clean_text(decomposed) == "ệ"


def test_clean_text_is_idempotent():
    s = "Thầy dạy rất nhiệt tình , hoà đồng   !!!"
    assert clean_text(clean_text(s)) == clean_text(s)


def test_dup_key_ignores_punctuation():
    assert dup_key("em xin cảm ơn .") == dup_key("em xin cảm ơn !") == "em xin cảm ơn"
